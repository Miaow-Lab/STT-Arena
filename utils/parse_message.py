"""Utilities for parsing model outputs into tool-call payloads."""

from __future__ import annotations

import json
import re


def parse_tool_call(text):
    parse_success = False
    result = {"think": None, "tool_call": None}
    text = text.strip()

    think_match = re.search(
        r'(?:<|@)think(?:>|@)\s*(.*?)(?:<|@)/think(?:>|@)',
        text,
        re.DOTALL | re.IGNORECASE,
    )
    if think_match:
        result["think"] = think_match.group(1).strip()
        text = text.replace(think_match.group(0), "").strip()

    tool_calls = re.findall(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', text, re.DOTALL)
    if not tool_calls:
        result["tool_call"] = {"error": "No <tool_call> found", "raw": text}
        return parse_success, result

    tool_call = tool_calls[0]
    try:
        tool_call_dict = json.loads(tool_call)
    except json.JSONDecodeError as exc:
        result["tool_call"] = {"error": f"Failed to parse tool_call JSON: {exc}", "raw": tool_call}
        return parse_success, result

    missing = [field for field in ("name", "arguments") if field not in tool_call_dict]
    if missing:
        result["tool_call"] = {"error": f"Missing required field(s): {missing}", "raw": tool_call_dict}
        return parse_success, result

    parse_success = True
    result["tool_call"] = tool_call_dict
    return parse_success, result
