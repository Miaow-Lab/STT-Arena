from __future__ import annotations

import json
import os
import time
from datetime import date, datetime
from typing import Any, Dict, List

from openai import OpenAI

from evaluation.tool_parser import extract_json_from_text, extract_tool_calls, message_to_dict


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


TESTED_MODEL_SYSTEM_PROMPT_NO_USER = """You are an assistant operating inside a tool-based benchmark environment.

Rules:
- Each turn must contain exactly one tool call.
- Never make parallel tool calls or return multiple tool calls in the same turn.
- Do not output a normal text response without a tool call, unless you are responding with exactly: Task Completed
- Prefer querying the environment before making changes.
- There is no user chat tool in this run. Complete the task directly using the available environment tools.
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


def _client(api_key: str | None = None, base_url: str | None = None) -> OpenAI:
    return OpenAI(
        api_key=api_key or os.getenv("OPENAI_API_KEY"),
        base_url=base_url or os.getenv("OPENAI_BASE_URL"),
    )


def _agent_log(sample_id: str, message: str) -> None:
    print(f"[Eval Agent][{sample_id}] {message}", flush=True)


def _build_tested_model_system_prompt(enable_user_simulator: bool) -> str:
    if enable_user_simulator:
        return TESTED_MODEL_SYSTEM_PROMPT_WITH_USER
    return TESTED_MODEL_SYSTEM_PROMPT_NO_USER


# 在 function_call_agent.py 中添加辅助函数
def _normalize_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """确保消息列表以 system 角色开头，且所有 system 消息合并为一个并置于最前。"""
    if not messages:
        return messages

    # 提取所有系统消息的内容并合并
    system_contents = []
    non_system = []
    for msg in messages:
        if msg.get("role") == "system":
            system_contents.append(msg.get("content", ""))
        else:
            non_system.append(msg)

    if system_contents:
        combined_system = "\n\n".join(system_contents)
        normalized = [{"role": "system", "content": combined_system}] + non_system
    else:
        normalized = non_system

    return normalized


def _build_hermes_tool_parser_safe_extra_body(extra_body: Any) -> Dict[str, Any]:
    merged: Dict[str, Any] = dict(extra_body) if isinstance(extra_body, dict) else {}
    merged.setdefault("enable_thinking", False)

    chat_template_kwargs = merged.get("chat_template_kwargs")
    if isinstance(chat_template_kwargs, dict):
        merged["chat_template_kwargs"] = dict(chat_template_kwargs)
    else:
        merged["chat_template_kwargs"] = {}
    merged["chat_template_kwargs"].setdefault("enable_thinking", False)
    return merged


def _call_chat_completion(
    model: str,
    messages: List[Dict[str, Any]],
    tools: List[Dict[str, Any]] | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    **kwargs: Any,
):
    # 规范化消息列表
    normalized_messages = _normalize_messages(messages)

    payload: Dict[str, Any] = {
        "model": model,
        "messages": normalized_messages,
    }
    if tools is not None:
        payload["tools"] = tools

    if tools is not None and "extra_body" not in kwargs:
        payload["extra_body"] = _build_hermes_tool_parser_safe_extra_body(None)

    for key, value in kwargs.items():
        if value is not None:
            if key == "extra_body" and tools is not None:
                payload[key] = _build_hermes_tool_parser_safe_extra_body(value)
                continue
            payload[key] = value
    
    max_retries = 5
    for attempt in range(max_retries):
        try:
            response = _client(api_key=api_key, base_url=base_url).chat.completions.create(**payload)
            # import pdb; pdb.set_trace()
            return response.choices[0].message
        except Exception as exc:
            wait_seconds = attempt * 10 + 10
            print(
                f"[Eval LLM] {model} error: {exc}. Retrying in {wait_seconds}s ({attempt + 1}/{max_retries})..."
            )
            time.sleep(wait_seconds)
    return None


def _parse_tool_args(tool_call: Any, sample_id: str, step_index: int) -> Dict[str, Any]:
    tool_name = getattr(getattr(tool_call, "function", None), "name", "") or "unknown"
    raw_arguments = getattr(getattr(tool_call, "function", None), "arguments", None)
    if isinstance(raw_arguments, dict):
        return raw_arguments

    if isinstance(raw_arguments, str):
        extracted_arguments = extract_json_from_text(raw_arguments)
        if isinstance(extracted_arguments, dict):
            return extracted_arguments

        stripped_arguments = raw_arguments.strip()
        if tool_name == "chat_with_user" and stripped_arguments:
            return {"message": stripped_arguments}

    raw_type = type(raw_arguments).__name__
    _agent_log(
        sample_id,
        (
            f"step {step_index + 1} invalid tool args for {tool_name} "
            f"raw_type={raw_type}, defaulting to empty dict"
        ),
    )
    return {}


def _handle_chat_with_user_tool(
    tool_call: Any,
    tool_args: Dict[str, Any],
    user_model: str,
    user_config: Dict[str, Any],
    user_chat_history: List[Dict[str, str]],
    user_model_kwargs: Dict[str, Any],
    sample_id: str,
    step_index: int,
) -> Dict[str, Any]:
    question = str(tool_args.get("message") or tool_args.get("question") or "").strip()
    _agent_log(sample_id, f"step {step_index + 1} asking user question={question[:120]!r}")
    reply = simulate_user_reply(
        user_model=user_model,
        user_config=user_config,
        question=question,
        chat_history=user_chat_history,
        **user_model_kwargs,
    )
    user_chat_history.append({"question": question, "reply": reply})
    _agent_log(sample_id, f"step {step_index + 1} user replied={reply[:120]!r}")
    return {
        "role": "tool",
        "tool_call_id": tool_call.id,
        "name": "chat_with_user",
        "content": reply,
    }


def _handle_env_tool_call(
    env: Any,
    tool_call: Any,
    tool_name: str,
    tool_args: Dict[str, Any],
    sample_id: str,
    step_index: int,
) -> tuple[Dict[str, Any], bool, bool]:
    try:
        observation, _reward, terminated, truncated, _info = env.env_step(
            {"name": tool_name, "params": tool_args}
        )
        if isinstance(observation, dict) and observation.get("error"):
            _agent_log(sample_id, f"step {step_index + 1} tool={tool_name} returned error={observation.get('error')}")
        else:
            _agent_log(sample_id, f"step {step_index + 1} tool={tool_name} returned terminated={terminated} truncated={truncated}")
    except Exception as exc:
        observation = {"error": str(exc)}
        terminated = False
        truncated = False
        _agent_log(sample_id, f"step {step_index + 1} tool={tool_name} crashed error={exc}")

    return (
        {
            "role": "tool",
            "tool_call_id": tool_call.id,
            "name": tool_name,
            "content": json.dumps(observation, ensure_ascii=False, default=_json_default),
        },
        terminated,
        truncated,
    )


def _normalize_tools(raw_tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for raw_tool in raw_tools or []:
        tool_payload = raw_tool.get("function") if raw_tool.get("type") == "function" else raw_tool
        if not isinstance(tool_payload, dict):
            continue
        normalized.append(
            {
                "name": str(tool_payload.get("name", "")).strip(),
                "description": str(tool_payload.get("description", "")).strip(),
                "parameters": _sanitize_schema(
                    tool_payload.get(
                        "parameters",
                        {"type": "object", "properties": {}, "required": []},
                    )
                ),
            }
        )
    return normalized


def _sanitize_schema(schema: Any) -> Dict[str, Any]:
    if not isinstance(schema, dict):
        return {"type": "string"}

    normalized = dict(schema)
    schema_type = normalized.get("type")
    if isinstance(schema_type, list):
        schema_type = next((item for item in schema_type if item != "null"), schema_type[0] if schema_type else "string")

    type_mapping = {
        "str": "string",
        "string": "string",
        "int": "integer",
        "integer": "integer",
        "float": "number",
        "number": "number",
        "bool": "boolean",
        "boolean": "boolean",
        "list": "array",
        "array": "array",
        "dict": "object",
        "object": "object",
    }
    schema_type = type_mapping.get(str(schema_type).strip().lower(), schema_type)

    if not schema_type:
        if "properties" in normalized:
            schema_type = "object"
        elif "items" in normalized:
            schema_type = "array"
        else:
            schema_type = "string"

    normalized["type"] = schema_type

    if schema_type == "object":
        properties = normalized.get("properties")
        if not isinstance(properties, dict):
            properties = {}
        normalized["properties"] = {key: _sanitize_schema(value) for key, value in properties.items() if isinstance(key, str)}

        required = normalized.get("required")
        if isinstance(required, list):
            normalized["required"] = [key for key in required if key in normalized["properties"]]
        else:
            normalized["required"] = []
    elif schema_type == "array":
        normalized["items"] = _sanitize_schema(normalized.get("items", {"type": "string"}))

    return normalized


def _build_openai_tools(raw_tools: List[Dict[str, Any]], include_chat_with_user: bool) -> List[Dict[str, Any]]:
    tools: List[Dict[str, Any]] = []
    for tool in _normalize_tools(raw_tools):
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["parameters"],
                },
            }
        )
    if include_chat_with_user:
        tools.append(CHAT_WITH_USER_TOOL)
    return tools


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


def _is_task_completed_message(content: str, tool_calls: List[Any]) -> bool:
    return not tool_calls and str(content or "").strip() == "Task Completed"


# 在 function_call_agent.py 中修改 simulate_user_reply 函数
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

    # 合并两个系统消息
    combined_system = USER_SIMULATOR_SYSTEM_PROMPT + "\n\n" + _build_user_prompt(user_config)
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": combined_system},
    ]
    for item in chat_history:
        messages.append({"role": "user", "content": item.get("question", "")})
        messages.append({"role": "assistant", "content": item.get("reply", "")})
    messages.append({"role": "user", "content": question})

    message = _call_chat_completion(model=user_model, messages=messages, **kwargs)
    if message is None:
        return fallback

    reply = _sanitize_user_reply(message.content or "")
    return reply or fallback


def run_function_call_agent(
    env: Any,
    raw_tools: List[Dict[str, Any]],
    user_query: str,
    user_config: Dict[str, Any],
    tested_model: str,
    user_model: str,
    tested_model_kwargs: Dict[str, Any],
    user_model_kwargs: Dict[str, Any],
    enable_user_simulator: bool = True,
    max_steps: int = 50,
    sample_id: str = "?",
    keep_reasoning_in_messages: bool = False,
) -> Dict[str, Any]:
    use_user_simulator = enable_user_simulator and bool(user_config) and bool(user_model)
    openai_tools = _build_openai_tools(raw_tools, include_chat_with_user=use_user_simulator)
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": _build_tested_model_system_prompt(use_user_simulator)},
        {"role": "user", "content": user_query},
    ]
    chatml_trajectory: List[Dict[str, Any]] = [{"role": "user", "content": user_query}]
    user_chat_history: List[Dict[str, str]] = []

    task_completed = False
    tool_call_count = 0
    env_exhausted = False

    _agent_log(sample_id, f"start tools={len(openai_tools)} user_simulator={'on' if use_user_simulator else 'off'}")

    for step_index in range(max_steps):
        if env_exhausted:
            _agent_log(sample_id, f"stop early env exhausted before step {step_index + 1}")
            break

        _agent_log(sample_id, f"step {step_index + 1}/{max_steps} requesting tested model")

        message = _call_chat_completion(
            model=tested_model,
            messages=messages,
            tools=openai_tools,
            **tested_model_kwargs,
        )
        if message is None:
            _agent_log(sample_id, f"step {step_index + 1} model call returned no message")
            break

        tool_calls = extract_tool_calls(message)
        assistant_message = message_to_dict(
            message,
            include_reasoning=keep_reasoning_in_messages,
        )
        assistant_trajectory_message = message_to_dict(message, include_reasoning=True)

        messages.append(assistant_message)
        chatml_trajectory.append(assistant_trajectory_message)

        if _is_task_completed_message(assistant_message.get("content", ""), tool_calls):
            task_completed = True
            _agent_log(sample_id, f"step {step_index + 1} task completed")
            break

        if not tool_calls:
            content_preview = str(assistant_message.get("content", "")).strip().replace("\n", " ")[:120]
            _agent_log(sample_id, f"step {step_index + 1} no tool call content={content_preview!r}")
            break

        _agent_log(sample_id, f"step {step_index + 1} processing tool_calls={len(tool_calls)}")

        for tool_index, tool_call in enumerate(tool_calls, 1):
            tool_name = tool_call.function.name
            tool_args = _parse_tool_args(tool_call, sample_id, step_index)
            tool_call_count += 1
            _agent_log(
                sample_id,
                f"step {step_index + 1} calling tool {tool_index}/{len(tool_calls)} name={tool_name}",
            )

            if tool_name == "chat_with_user":
                if not use_user_simulator:
                    tool_message = {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_name,
                        "content": json.dumps(
                            {"error": "chat_with_user is disabled in no-user mode"},
                            ensure_ascii=False,
                            default=_json_default,
                        ),
                    }
                    messages.append(tool_message)
                    chatml_trajectory.append(tool_message)
                    _agent_log(sample_id, f"step {step_index + 1} chat_with_user rejected in no-user mode")
                    continue
                tool_message = _handle_chat_with_user_tool(
                    tool_call=tool_call,
                    tool_args=tool_args,
                    user_model=user_model,
                    user_config=user_config,
                    user_chat_history=user_chat_history,
                    user_model_kwargs=user_model_kwargs,
                    sample_id=sample_id,
                    step_index=step_index,
                )
                messages.append(tool_message)
                chatml_trajectory.append(tool_message)
                continue

            tool_message, terminated, truncated = _handle_env_tool_call(
                env=env,
                tool_call=tool_call,
                tool_name=tool_name,
                tool_args=tool_args,
                sample_id=sample_id,
                step_index=step_index,
            )
            messages.append(tool_message)
            chatml_trajectory.append(tool_message)

            if terminated or truncated:
                env_exhausted = True
                _agent_log(
                    sample_id,
                    f"step {step_index + 1} tool {tool_index}/{len(tool_calls)} marked env exhausted",
                )
                break

    _agent_log(sample_id, f"done task_completed={task_completed} tool_call_count={tool_call_count}")

    return {
        "task_completed": task_completed,
        "tool_call_count": tool_call_count,
        "user_chat_history": user_chat_history,
        "chatml_trajectory": chatml_trajectory,
    }
