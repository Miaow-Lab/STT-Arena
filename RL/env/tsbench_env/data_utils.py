from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List


def _json_default(value: Any) -> Any:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return str(value)


def read_json(path: str) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str, data: Any) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )


def _normalize_json_schema(schema: Any) -> Dict[str, Any]:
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
        normalized["properties"] = {
            key: _normalize_json_schema(value)
            for key, value in properties.items()
            if isinstance(key, str)
        }
        required = normalized.get("required")
        if isinstance(required, list):
            normalized["required"] = [key for key in required if key in normalized["properties"]]
        else:
            normalized["required"] = []
    elif schema_type == "array":
        normalized["items"] = _normalize_json_schema(normalized.get("items", {"type": "string"}))

    return normalized


def _normalize_tool(tool: Any) -> Dict[str, Any] | None:
    if not isinstance(tool, dict):
        return None

    payload = tool.get("function") if tool.get("type") == "function" else tool
    if not isinstance(payload, dict):
        return None

    name = str(payload.get("name", "")).strip()
    if not name:
        return None

    return {
        "type": "function",
        "function": {
            "name": name,
            "description": str(payload.get("description", "")).strip(),
            "parameters": _normalize_json_schema(
                payload.get("parameters", {"type": "object", "properties": {}, "required": []})
            ),
        },
    }


def _normalize_tools(raw_tools: Any) -> List[Dict[str, Any]]:
    if not isinstance(raw_tools, list):
        return []
    return [tool for tool in (_normalize_tool(item) for item in raw_tools) if tool is not None]


def _parse_bool(value: Any, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes"}:
            return True
        if lowered in {"false", "0", "no"}:
            return False
    return default


def _as_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def normalize_benchmark_item(item: Dict[str, Any], index: int) -> Dict[str, Any]:
    if not isinstance(item, dict):
        return {}

    if any(key in item for key in ("agent_input", "environment", "check_config")):
        normalized = dict(item)
        metadata = _as_dict(normalized.get("metadata"))
        environment = _as_dict(normalized.get("environment"))
        check_config = _as_dict(normalized.get("check_config"))
        agent_input = _as_dict(normalized.get("agent_input"))
        user_model = _as_dict(normalized.get("user_model"))
        agent_input["tools"] = _normalize_tools(agent_input.get("tools", []))
        if not metadata.get("env_class_name") and environment.get("class_name"):
            metadata["env_class_name"] = str(environment.get("class_name", "")).strip()
        if not check_config.get("type"):
            task_solvable = _parse_bool(metadata.get("task_solvable"), default=True)
            check_config["type"] = "impossible_task_judge" if not task_solvable else "check_functions"
        normalized["metadata"] = metadata
        normalized["environment"] = {
            "class_code": str(environment.get("class_code", "")).strip(),
            **({"class_name": str(environment.get("class_name", "")).strip()} if str(environment.get("class_name", "")).strip() else {}),
            "init_config": _as_dict(environment.get("init_config")),
            **({"env_id": str(environment.get("env_id", "")).strip()} if str(environment.get("env_id", "")).strip() else {}),
        }
        normalized["agent_input"] = agent_input
        normalized["user_model"] = user_model
        normalized["check_config"] = check_config
        if not normalized.get("sample_id"):
            normalized["sample_id"] = str(normalized.get("task_id") or f"task_{index:03d}")
        return normalized

    sample_id = str(item.get("task_id") or item.get("sample_id") or f"task_{index:03d}").strip()
    difficulty = str(item.get("difficulty", "")).strip().lower()
    conflict_type = str(item.get("conflict_type", "")).strip().upper()
    task_solvable = _parse_bool(item.get("task_solvable"), default=True)
    user_query = str(item.get("user_query", "")).strip()
    checklist = _as_list(item.get("checklist"))
    check_functions = _as_list(item.get("check_functions"))
    env_code = str(item.get("env_code", "")).strip()
    env_class_name = str(item.get("env_class_name", "")).strip()
    impossible_rationale = str(item.get("impossible_rationale", "")).strip()
    check_type = str(item.get("check_type", "")).strip() or (
        "impossible_task_judge" if not task_solvable else "check_functions"
    )
    init_config = _as_dict(item.get("init_config"))
    story_context = _as_dict(item.get("story_context"))
    user_model = _as_dict(item.get("user_model"))

    check_config: Dict[str, Any] = {
        "type": check_type,
        "task": user_query,
    }
    if check_type == "impossible_task_judge":
        if impossible_rationale:
            check_config["impossible_rationale"] = impossible_rationale
        if story_context:
            check_config["story_context"] = story_context
    else:
        check_config["checklist"] = checklist
        check_config["check_functions"] = check_functions

    return {
        "sample_id": sample_id,
        "metadata": {
            "difficulty": difficulty,
            "conflict_type": conflict_type,
            "task_solvable": task_solvable,
            **({"env_class_name": env_class_name} if env_class_name else {}),
        },
        "agent_input": {
            "user_query": user_query,
            "tools": _normalize_tools(item.get("tools", [])),
        },
        "environment": {
            "class_code": env_code,
            **({"class_name": env_class_name} if env_class_name else {}),
            "init_config": init_config,
        },
        "user_model": user_model,
        "check_config": check_config,
    }


def load_benchmark_items(path: str) -> List[Dict[str, Any]]:
    data = read_json(path)
    if isinstance(data, dict):
        if isinstance(data.get("samples"), list):
            data = data.get("samples", [])
        else:
            data = list(data.values())
    if not isinstance(data, list):
        return []
    return [normalized for index, item in enumerate(data, 1) if (normalized := normalize_benchmark_item(item, index))]