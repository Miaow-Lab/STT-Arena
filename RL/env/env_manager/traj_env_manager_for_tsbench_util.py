from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

# System prompt for non-conversational action agent (single-turn task, terminated by "Task Completed")
tsbench_non_conversational_system_prompt = \
"""You are a helpful assistant operating inside a tool-based benchmark environment. When given a specific task, your goal is to complete it step-by-step using available tools.
- At each step, select exactly one tool from the tool list and fill in all required parameters with valid values. Avoid making parallel tool calls in one step.
- When you believe the task has been completed, respond only with 'Task Completed' to end the trajectory, without adding any other content or making any tool calls.
- It is recommended to first call query tools to gather sufficient information, then use modification tools to complete the task. Adjust actions promptly based on tool results.
- Do not invent tool results or hidden state.
"""

# System prompt for conversational action agent (multi-turn task, terminated by user ###STOP###)
tsbench_conversational_system_prompt = \
"""You are a helpful assistant operating inside a tool-based benchmark environment. Your goal is to fulfill the user's requests step-by-step using available tools, while proactively communicating with the user when necessary, until the user ends the conversation.
At each step, you will receive either the user's task/reply or the environment's tool call result.
- If you lack essential information to complete the task or perform a tool call, and it cannot be obtained through the existing tool set, use chat_with_user to ask the user for specific details.
- If you can proceed with current information, select exactly one tool and provide complete, valid parameters. Avoid making parallel tool calls or calling a tool while interacting with the user in one step.
- It is recommended to first call query tools to gather sufficient information, then use modification tools to complete the task. Adjust actions promptly based on tool results.
- Do not invent tool results or hidden state.
"""


def merge_tools_into_system_prompt(
    system_prompt: str | None = None,
    tools: Optional[List[Dict[str, Any]]] = None,
) -> str:
    if not tools:
        return system_prompt if system_prompt else ""

    output: List[str] = []
    if system_prompt:
        output.append(system_prompt)
        output.append("\n\n")

    output.append("# Tools\n\n")
    output.append("You may call one or more functions to assist with the user query.\n\n")
    output.append("You are provided with function signatures within <tools></tools> XML tags:\n")
    output.append("<tools>")
    for tool in tools:
        output.append("\n")
        output.append(json.dumps(tool, ensure_ascii=False))
    output.append("\n</tools>\n\n")
    output.append("For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n")
    output.append("<tool_call>\n")
    output.append('{"name": <function-name>, "arguments": <args-json-object>}\n')
    output.append("</tool_call>")
    return "".join(output)


def construct_system_prompt(env_name: str, env_introduction: str, tools: Optional[List[Dict[str, Any]]]) -> str:
    """Construct system prompt based on TSBench environment type (conversational or non-conversational)."""
    if env_name in ("tsbench_conversation_rl", "tsbench_full_user_rl"):
        system_prompt = tsbench_conversational_system_prompt
    elif env_name in ("tsbench_non_conversation_rl",):
        system_prompt = tsbench_non_conversational_system_prompt
    else:
        raise RuntimeError(f"Unknown env_name: {env_name}")

    # If env introduction is provided, add it to system prompt
    if env_introduction:
        system_prompt = f"{system_prompt}\n\nThe following is an introduction to the current environment:\n{env_introduction}"

    # In Prompt mode, merge tool information into system prompt
    system_prompt = merge_tools_into_system_prompt(system_prompt=system_prompt, tools=tools)
    return system_prompt


def format_observation_message(observation: Dict[str, Any]) -> Dict[str, str]:
    obs_type = str(observation.get("type", "user")).strip().lower()
    obs_content = str(observation.get("content", ""))
    if obs_type == "tool":
        return {"role": "user", "content": f"<tool_response>\n{obs_content}\n</tool_response>"}
    return {"role": "user", "content": obs_content}
