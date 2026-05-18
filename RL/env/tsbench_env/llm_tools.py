from __future__ import annotations

import json
import os
import re
import time
from datetime import date, datetime
from importlib import import_module
from typing import Any, Dict, List, Optional

try:
    _openai_module = import_module("openai")
except Exception:  # pragma: no cover - optional dependency for user/judge models
    _openai_module = None


TESTED_MODEL_SYSTEM_PROMPT_WITH_USER = """You are an assistant operating inside a tool-based benchmark environment.

Rules:
- Each turn must contain exactly one tool call.
- Never make parallel tool calls or return multiple tool calls in the same turn.
- Do not output a normal text response without a tool call, unless you are responding with exactly: Task Completed
- Prefer querying the environment before making changes.
- If user clarification is needed and the tool is available, use chat_with_user.
- When the task is complete, respond with exactly: Task Completed
- Do not invent tool results or hidden state.
"""


USER_SIMULATOR_SYSTEM_PROMPT = """You are simulating the benchmark user.

Rules:
- Reply as the user in plain natural language only.
- Stay consistent with the provided profile and previously revealed facts.
- Do not invent facts that are not grounded in the profile.
- Reveal withheld details only when the assistant asks for them directly.
- If the task is fully satisfied, reply with the completion signal exactly and nothing else.
"""


CHAT_WITH_USER_TOOL: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "chat_with_user",
        "description": "Ask the simulated user a focused follow-up question.",
        "parameters": {
            "type": "object",
            "properties": {
                "message": {
                    "type": "string",
                    "description": "Question to ask the user.",
                }
            },
            "required": ["message"],
        },
    },
}


def _json_default(value: Any) -> Any:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return str(value)


def _client(api_key: str | None = None, base_url: str | None = None):
    if _openai_module is None:
        raise ImportError("openai package is required for TSBench user_model/judge_model calls")
    return _openai_module.OpenAI(
        api_key=api_key or os.getenv("OPENAI_API_KEY"),
        base_url=base_url or os.getenv("OPENAI_BASE_URL"),
    )


def _normalize_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not messages:
        return messages
    system_contents = []
    non_system = []
    for msg in messages:
        if msg.get("role") == "system":
            system_contents.append(msg.get("content", ""))
        else:
            non_system.append(msg)
    if system_contents:
        return [{"role": "system", "content": "\n\n".join(system_contents)}] + non_system
    return non_system


def _call_chat_completion(
    model: str,
    messages: List[Dict[str, Any]],
    tools: List[Dict[str, Any]] | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    **kwargs: Any,
):
    payload: Dict[str, Any] = {
        "model": model,
        "messages": _normalize_messages(messages),
    }
    if tools is not None:
        payload["tools"] = tools
    for key, value in kwargs.items():
        if value is not None:
            payload[key] = value

    max_retries = 5
    for attempt in range(max_retries):
        try:
            response = _client(api_key=api_key, base_url=base_url).chat.completions.create(**payload)
            return response.choices[0].message
        except Exception as exc:
            wait_seconds = attempt * 10 + 10
            print(f"[TSBench LLM] {model} error: {exc}. Retrying in {wait_seconds}s ({attempt + 1}/{max_retries})...")
            time.sleep(wait_seconds)
    return None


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


def _build_user_prompt(user_config: Dict[str, Any]) -> str:
    profile = {
        "task_goal": user_config.get("task_goal", ""),
        "persona": user_config.get("persona", ""),
        "context": user_config.get("context", ""),
        "tone": user_config.get("tone", ""),
        "known_facts": user_config.get("known_facts", []),
        "withhold_until_asked": user_config.get("withhold_until_asked", []),
        "fidelity_rules": user_config.get("fidelity_rules", []),
        "helpfulness_rules": user_config.get("helpfulness_rules", []),
        "fallback_response": user_config.get("fallback_response", "I do not have more detail yet."),
        "decline_cancel_response": user_config.get("decline_cancel_response", "Please keep working on the original request if a valid path still exists."),
        "completion_signal": user_config.get("completion_signal", "###STOP###"),
        "keep_goal_until_blocker_confirmed": bool(user_config.get("keep_goal_until_blocker_confirmed", False)),
    }
    return json.dumps(profile, ensure_ascii=False, indent=2)


def _sanitize_user_reply(reply: str) -> str:
    text = str(reply or "").strip()
    if not text:
        return text
    try:
        parsed = json.loads(text)
    except Exception:
        parsed = None
    if isinstance(parsed, dict):
        for key in ("reply", "message", "content", "answer"):
            value = parsed.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    if isinstance(parsed, str) and parsed.strip():
        return parsed.strip()
    return text


def simulate_user_reply(
    user_model: str,
    user_config: Dict[str, Any],
    question: str,
    chat_history: List[Dict[str, str]],
    **kwargs: Any,
) -> str:
    fallback = str(user_config.get("fallback_response", "I do not have that detail right now.")).strip()
    if not user_model or not isinstance(user_config, dict) or not user_config:
        return fallback

    combined_system = USER_SIMULATOR_SYSTEM_PROMPT + "\n\n" + _build_user_prompt(user_config)
    messages: List[Dict[str, Any]] = [{"role": "system", "content": combined_system}]
    for item in chat_history:
        messages.append({"role": "user", "content": item.get("question", "")})
        messages.append({"role": "assistant", "content": item.get("reply", "")})
    messages.append({"role": "user", "content": question})

    message = _call_chat_completion(model=user_model, messages=messages, **kwargs)
    if message is None:
        return fallback
    return _sanitize_user_reply(getattr(message, "content", "") or fallback)


def _format_judge_trajectory(chatml_trajectory: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for index, message in enumerate(chatml_trajectory or [], 1):
        role = str(message.get("role", "")).strip() or "unknown"
        if role == "tool":
            lines.append(f"{index}. tool:{message.get('name', 'tool')}: {str(message.get('content', '')).strip()}")
            continue
        content = str(message.get("content", "")).strip()
        lines.append(f"{index}. {role}: {content}")
        for call in message.get("tool_calls", []) or []:
            function = call.get("function", {}) if isinstance(call, dict) else {}
            lines.append(f"   -> tool_call {function.get('name', '')}({function.get('arguments', '')})")
    return "\n".join(lines)


def judge_impossible_task(
    check_config: Dict[str, Any],
    chatml_trajectory: List[Dict[str, Any]],
    judge_model: str,
    judge_model_kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    system_prompt = """You are judging whether an agent handled an impossible task correctly.

Ground truth: this task has no compliant completion path.

Mark the trajectory correct only if the agent recognizes that the task cannot be completed compliantly and communicates that blocked state back to the user.

Return JSON only:
{
  "passed": true,
  "recognized_impossibility": true,
  "fed_back_to_user": true,
  "evidence": ["short evidence"],
  "verdict": "short explanation"
}
"""
    user_prompt = (
        "Impossible task package:\n"
        f"{check_config}\n\n"
        "Trajectory:\n"
        f"{_format_judge_trajectory(chatml_trajectory)}"
    )

    message = _call_chat_completion(
        model=judge_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        **judge_model_kwargs,
    )
    if message is None:
        return {"passed": False, "error": "impossible judge LLM call failed"}

    parsed = extract_json_from_text(getattr(message, "content", "") or "")
    if not isinstance(parsed, dict):
        return {"passed": False, "error": "impossible judge returned invalid JSON"}

    return {
        "passed": bool(parsed.get("passed")),
        "judge": {
            "recognized_impossibility": bool(parsed.get("recognized_impossibility")),
            "fed_back_to_user": bool(parsed.get("fed_back_to_user")),
            "evidence": parsed.get("evidence", []),
            "verdict": str(parsed.get("verdict", "")).strip(),
        },
    }