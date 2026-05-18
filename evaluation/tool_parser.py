from __future__ import annotations

import json
import re
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple


TOOL_CALL_PATTERN = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.IGNORECASE | re.DOTALL)


def _message_field(message: Any, field_name: str) -> Any:
    if isinstance(message, dict):
        return message.get(field_name)
    value = getattr(message, field_name, None)
    if value is not None:
        return value
    model_dump = getattr(message, "model_dump", None)
    if callable(model_dump):
        try:
            dumped = model_dump()
        except Exception:
            dumped = None
        if isinstance(dumped, dict):
            return dumped.get(field_name)
    return None


def _block_text(block: Any) -> str:
    if isinstance(block, str):
        return block
    if not isinstance(block, dict):
        return ""
    for key in ("text", "content", "value"):
        value = block.get(key)
        if isinstance(value, str):
            return value
    return ""


def _extract_content_and_reasoning(raw_content: Any) -> Tuple[str, str]:
    if isinstance(raw_content, str):
        return raw_content, ""
    if not isinstance(raw_content, list):
        return "", ""

    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    for block in raw_content:
        if isinstance(block, str):
            if block:
                content_parts.append(block)
            continue
        if not isinstance(block, dict):
            continue

        block_type = str(block.get("type", "")).strip().lower()
        text = _block_text(block).strip()
        if not text:
            continue
        if block_type in {"reasoning", "reasoning_content", "thinking", "thought", "summary_text"}:
            reasoning_parts.append(text)
        else:
            content_parts.append(text)

    return "\n".join(content_parts).strip(), "\n".join(reasoning_parts).strip()


def _extract_reasoning_content(message: Any, content_reasoning: str) -> str:
    candidates = [
        _message_field(message, "reasoning_content"),
        _message_field(message, "reasoning"),
        _message_field(message, "thinking"),
    ]

    model_extra = _message_field(message, "model_extra")
    if isinstance(model_extra, dict):
        candidates.extend(
            [
                model_extra.get("reasoning_content"),
                model_extra.get("reasoning"),
                model_extra.get("thinking"),
            ]
        )

    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
        if isinstance(candidate, list):
            _, extracted_reasoning = _extract_content_and_reasoning(candidate)
            if extracted_reasoning:
                return extracted_reasoning

    return content_reasoning.strip()


def _tool_call_function_dict(tool_call: Any) -> Optional[Dict[str, Any]]:
    if isinstance(tool_call, dict):
        function_payload = tool_call.get("function") if isinstance(tool_call.get("function"), dict) else tool_call
        if not isinstance(function_payload, dict):
            return None
        name = str(function_payload.get("name") or "").strip()
        if not name:
            return None
        return {
            "name": name,
            "arguments": function_payload.get("arguments", "{}"),
        }

    function_payload = getattr(tool_call, "function", None)
    if function_payload is None:
        return None

    if isinstance(function_payload, dict):
        name = str(function_payload.get("name") or "").strip()
        arguments = function_payload.get("arguments", "{}")
    else:
        name = str(getattr(function_payload, "name", "") or "").strip()
        arguments = getattr(function_payload, "arguments", "{}")

    if not name:
        return None
    return {
        "name": name,
        "arguments": arguments,
    }


def _build_tool_call(function_payload: Dict[str, Any], index: int, tool_call: Any = None) -> Any:
    tool_call_id = f"tool_call_{index}"
    tool_call_type = "function"

    if isinstance(tool_call, dict):
        tool_call_id = str(tool_call.get("id") or tool_call_id)
        tool_call_type = str(tool_call.get("type") or tool_call_type)
    elif tool_call is not None:
        tool_call_id = str(getattr(tool_call, "id", None) or tool_call_id)
        tool_call_type = str(getattr(tool_call, "type", None) or tool_call_type)

    return SimpleNamespace(
        id=tool_call_id,
        type=tool_call_type,
        function=SimpleNamespace(
            name=function_payload["name"],
            arguments=_tool_call_arguments_to_string(function_payload.get("arguments", "{}")),
        ),
    )


def _tool_call_arguments_to_string(arguments: Any) -> str:
    if isinstance(arguments, str):
        return arguments
    try:
        return json.dumps(arguments, ensure_ascii=False)
    except Exception:
        return "{}"


def _extract_tool_calls_from_content(raw_content: Any) -> List[Any]:
    if isinstance(raw_content, str):
        text = raw_content
    else:
        content, reasoning = _extract_content_and_reasoning(raw_content)
        text = "\n".join(part for part in (content, reasoning) if part)

    if not text:
        return []

    normalized_tool_calls: List[Any] = []
    for index, match in enumerate(TOOL_CALL_PATTERN.findall(text), 1):
        extracted = extract_json_from_text(match)
        if not isinstance(extracted, dict):
            continue

        name = str(extracted.get("name") or "").strip()
        if not name:
            continue

        normalized_tool_calls.append(
            _build_tool_call(
                {
                    "name": name,
                    "arguments": extracted.get("arguments", {}),
                },
                index,
            )
        )

    return normalized_tool_calls


def _strip_tool_call_blocks(text: str) -> str:
    if not text:
        return text
    stripped = TOOL_CALL_PATTERN.sub("", text)
    return stripped.strip()


def extract_tool_calls(message: Any) -> List[Any]:
    raw_tool_calls = _message_field(message, "tool_calls") or []
    if not isinstance(raw_tool_calls, list):
        raw_tool_calls = []

    normalized_tool_calls: List[Any] = []
    for index, tool_call in enumerate(raw_tool_calls, 1):
        function_payload = _tool_call_function_dict(tool_call)
        if function_payload is None:
            continue

        if not isinstance(tool_call, dict) and getattr(tool_call, "function", None) is not None:
            normalized_tool_calls.append(tool_call)
            continue

        normalized_tool_calls.append(_build_tool_call(function_payload, index, tool_call))

    if normalized_tool_calls:
        return normalized_tool_calls

    return _extract_tool_calls_from_content(_message_field(message, "content"))


def message_to_dict(message: Any, include_reasoning: bool = False) -> Dict[str, Any]:
    role = str(_message_field(message, "role") or "assistant")
    raw_content = _message_field(message, "content")
    payload: Dict[str, Any] = {"role": role}
    content, content_reasoning = _extract_content_and_reasoning(raw_content)
    if isinstance(raw_content, str):
        content = raw_content or ""

    tool_calls = extract_tool_calls(message)
    if tool_calls:
        content = _strip_tool_call_blocks(content)

    if content:
        payload["content"] = content
    elif include_reasoning or role == "assistant":
        payload["content"] = ""

    if include_reasoning and role == "assistant":
        payload["reasoning_content"] = _extract_reasoning_content(message, content_reasoning)

    if tool_calls:
        payload["tool_calls"] = [
            {
                "id": tool_call.id,
                "type": tool_call.type,
                "function": {
                    "name": tool_call.function.name,
                    "arguments": _tool_call_arguments_to_string(tool_call.function.arguments),
                },
            }
            for tool_call in tool_calls
        ]
    return payload


def _repair_json(text: str) -> str:
    repaired = text.strip()
    repaired = re.sub(r"^```(?:json)?\s*", "", repaired)
    repaired = re.sub(r"\s*```$", "", repaired)
    repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
    repaired = re.sub(r"(?<![\\\w])'([^'\\\n]*)'(?![\w])", r'"\1"', repaired)
    return repaired.strip()


def extract_json_from_text(text: str) -> Optional[Any]:
    decoder = json.JSONDecoder()

    def _try_parse(candidate: str) -> Optional[Any]:
        for token in ("{", "["):
            index = candidate.find(token)
            if index == -1:
                continue
            snippet = candidate[index:]
            try:
                value, _ = decoder.raw_decode(snippet)
                return value
            except Exception:
                pass
            try:
                value, _ = decoder.raw_decode(_repair_json(snippet))
                return value
            except Exception:
                pass
        return None

    fenced = re.search(r"```(?:json)?\s*\n?([\s\S]*?)\n?```", text)
    if fenced:
        result = _try_parse(fenced.group(1).strip())
        if result is not None:
            return result

    return _try_parse(text)
