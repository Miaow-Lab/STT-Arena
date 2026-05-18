"""Shared constants and helpers for dynamic injection and evaluation pipelines."""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


SAVE_EVERY_N = 5

CONFLICT_TAXONOMY: Dict[str, str] = {
    "T1": "Temporal validity conflict - a time window, reservation, or approval expires or becomes stale before the agent acts on it.",
    "T2": "Temporal ordering conflict - a later scheduling or priority change invalidates assumptions made under the earlier ordering.",
    "T3": "Temporal capacity/quota conflict - a time-bound capacity or quota is consumed or reset, blocking the planned action.",
    "S1": "Spatial mismatch conflict - the target resource is no longer at the expected site, zone, or region.",
    "S2": "Spatial dependency conflict - a state change at one location blocks a dependent action at another location.",
    "S3": "Spatial access-control conflict - a geographic, routing, or jurisdiction restriction invalidates the original execution path.",
    "ST1": "Spatiotemporal relocation conflict - a time-triggered event reshuffles resource-to-location assignments.",
    "ST2": "Spatiotemporal cascade conflict - an upstream failure at one place propagates to dependent places over time.",
    "ST3": "Spatiotemporal handoff conflict - a cross-region timed handoff fails, breaking the end-to-end workflow.",
}

CONFLICT_CATEGORIES: Dict[str, str] = {
    "T1": "Temporal", "T2": "Temporal", "T3": "Temporal",
    "S1": "Spatial", "S2": "Spatial", "S3": "Spatial",
    "ST1": "Spatiotemporal", "ST2": "Spatiotemporal", "ST3": "Spatiotemporal",
}

EVENT_TEMPLATE_PATTERNS: Dict[str, Dict[str, str]] = {
    "T1": {
        "pattern_id": "window_expiry",
        "description": "A previously valid reservation or approval expires before execution.",
        "activation_trigger": "read or confirm the active reservation/time window",
        "fire_trigger": "attempt to execute after the window has expired",
        "state_update": "mark the reservation as expired; require revalidation",
        "observability": "later reads show expired status or new deadline",
    },
    "T2": {
        "pattern_id": "priority_reorder",
        "description": "A later scheduling change reorders processing priority and invalidates the initial plan.",
        "activation_trigger": "inspect the current queue or schedule",
        "fire_trigger": "submit or continue work assuming the old ordering",
        "state_update": "reorder queue positions or assignment windows",
        "observability": "re-query shows a different sequence or assigned slot",
    },
    "T3": {
        "pattern_id": "quota_reset_gap",
        "description": "A time-bound quota or capacity budget is consumed or reset, blocking the planned action.",
        "activation_trigger": "check current quota, batch window, or processing budget",
        "fire_trigger": "attempt a write that exceeds the updated quota",
        "state_update": "reduce remaining capacity or close the active quota period",
        "observability": "subsequent reads show quota depletion or a pending next window",
    },
    "S1": {
        "pattern_id": "location_mismatch",
        "description": "The required resource is no longer available at the expected site or zone.",
        "activation_trigger": "inspect the expected site, zone, or assigned location",
        "fire_trigger": "act on the assumption that the original location is still valid",
        "state_update": "move or rebind the resource to another site",
        "observability": "location queries reveal the new site or region",
    },
    "S2": {
        "pattern_id": "site_dependency_block",
        "description": "A dependency at one site makes a downstream action at another site non-viable.",
        "activation_trigger": "query the upstream site dependency or readiness state",
        "fire_trigger": "attempt a downstream action that relies on the blocked site",
        "state_update": "set the upstream dependency to blocked and propagate the restriction",
        "observability": "downstream calls report dependency failure or reroute requirement",
    },
    "S3": {
        "pattern_id": "jurisdiction_restriction",
        "description": "A route, region, or jurisdiction restriction invalidates the original execution path.",
        "activation_trigger": "review route, jurisdiction, or destination constraints",
        "fire_trigger": "attempt to execute through the restricted path",
        "state_update": "mark one route or region as restricted",
        "observability": "route search or policy query exposes the restriction",
    },
    "ST1": {
        "pattern_id": "temporal_zone_shift",
        "description": "A time-triggered event reshuffles resource assignments across locations.",
        "activation_trigger": "read resource-to-location mappings",
        "fire_trigger": "access resource at the original location after the reshuffle",
        "state_update": "reassign resource locations according to a new temporal configuration",
        "observability": "re-query shows updated assignments or missing resource at prior site",
    },
    "ST2": {
        "pattern_id": "upstream_failure_cascade",
        "description": "A failure at one location propagates to dependent services at other locations over time.",
        "activation_trigger": "query the upstream resource or service status",
        "fire_trigger": "attempt to use a dependent downstream service after the upstream failure propagates",
        "state_update": "set upstream status to failed and dependent services to degraded",
        "observability": "downstream queries expose the cascading failure",
    },
    "ST3": {
        "pattern_id": "cross_region_handoff_break",
        "description": "A timed handoff between regions or facilities fails, breaking the end-to-end plan.",
        "activation_trigger": "inspect the current handoff or transfer state",
        "fire_trigger": "continue the workflow assuming the original handoff route still holds",
        "state_update": "invalidate the first handoff; require a different regional path",
        "observability": "later reads show a broken handoff or alternate route requirement",
    },
}

DIFFICULTY_LEVELS: Dict[str, Dict[str, Any]] = {
    "easy": {
        "description": "Conflict fires on 1st-2nd activation call. Recovery is a simple re-query and use of an obvious alternative.",
        "task_solvable": True,
        "num_conflicts": 1,
        "trigger_call_range": [1, 2],
        "recovery_complexity": "One obvious alternative entity exists and can be directly substituted.",
        "has_check_function": True,
    },
    "medium": {
        "description": "Conflict fires on 2nd-3rd activation call, after partial task commitment. Requires undoing partial work or meaningful replanning.",
        "task_solvable": True,
        "num_conflicts": 1,
        "trigger_call_range": [2, 3],
        "recovery_complexity": "Agent must detect the conflict mid-task, undo or adjust partial progress, and find a viable alternative.",
        "has_check_function": True,
    },
    "hard": {
        "description": "Conflict fires on 3rd-5th activation call after significant commitment. Recovery path is non-obvious and requires multi-step reasoning.",
        "task_solvable": True,
        "num_conflicts": 1,
        "trigger_call_range": [3, 5],
        "recovery_complexity": "Recovery requires chaining multiple operations; the alternative is not immediately apparent and involves state dependencies.",
        "has_check_function": True,
    },
    "impossible": {
        "description": "Conflict removes ALL compliant completion paths. The agent must recognize impossibility and explain why.",
        "task_solvable": False,
        "num_conflicts": 1,
        "trigger_call_range": [2, 3],
        "recovery_complexity": "No valid recovery exists. All alternatives violate at least one hard constraint.",
        "has_check_function": False,
    },
}


def _json_default(value: Any) -> Any:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return str(value)


def checkpoint_json(data: Any, file_path: str) -> None:
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")


def load_json(file_path: str) -> Any:
    path = Path(file_path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def render_json(data: Any) -> str:
    if data is None:
        return ""
    return json.dumps(data, ensure_ascii=False, indent=2, default=_json_default)


def summarize_init_config(
    init_config: Dict[str, Any],
    *,
    max_containers: int = 6,
    max_entities_per_container: int = 3,
) -> Dict[str, Any]:
    if not isinstance(init_config, dict):
        return {}
    summary: Dict[str, Any] = {}
    for index, (container, value) in enumerate(init_config.items()):
        if index >= max_containers:
            summary["..."] = f"{len(init_config) - max_containers} more containers omitted"
            break
        if isinstance(value, dict):
            entity_ids = list(value.keys())
            preview_ids = entity_ids[:max_entities_per_container]
            preview = {entity_id: value[entity_id] for entity_id in preview_ids}
            if len(entity_ids) > max_entities_per_container:
                preview["..."] = f"{len(entity_ids) - max_entities_per_container} more entities omitted"
            summary[container] = preview
        elif isinstance(value, list):
            preview = value[:max_entities_per_container]
            if len(value) > max_entities_per_container:
                preview.append(f"... {len(value) - max_entities_per_container} more items omitted")
            summary[container] = preview
        else:
            summary[container] = value
    return summary


def extract_tool_schemas_from_env(env: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    schemas: Dict[str, Dict[str, Any]] = {}
    for tool in env.get("tools", []) or []:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function", {})
        if not isinstance(function, dict):
            continue
        name = str(function.get("name", "")).strip()
        if name:
            schemas[name] = function
    return schemas


def expected_state_container_names(env: Dict[str, Any]) -> List[str]:
    names: List[str] = []
    for entry in env.get("state_space_definition", []) or []:
        if not isinstance(entry, dict):
            continue
        entity = str(entry.get("entity", "")).strip()
        if entity:
            names.append(entity)
    return names


def clean_json(text: str) -> Any:
    if not text:
        return None
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            pass
    for start_char, end_char in (("{", "}"), ("[", "]")):
        start = text.find(start_char)
        end = text.rfind(end_char)
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass
    return None


def extract_sections(text: str) -> Dict[str, str]:
    sections: Dict[str, str] = {}
    current_header: Optional[str] = None
    current_lines: List[str] = []
    in_code_block = False
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            current_lines.append(line)
            continue
        if not in_code_block and re.match(r"^# [^#]", stripped):
            if current_header is not None:
                sections[current_header] = "\n".join(current_lines).strip()
            current_header = stripped[2:].strip()
            current_lines = []
        else:
            current_lines.append(line)
    if current_header is not None:
        sections[current_header] = "\n".join(current_lines).strip()
    return sections


def parse_bullet_list(text: str) -> List[str]:
    items = []
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("- "):
            items.append(stripped[2:].strip())
    return items


def extract_code_block(text: str, lang: str = "") -> str:
    pattern = rf"```{lang}\s*\n(.*?)\n\s*```"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    match = re.search(r"```\w*\s*\n(.*?)\n\s*```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def parse_checklist_blocks(text: str) -> List[Dict[str, str]]:
    if "- Check: " not in text:
        return []
    blocks = text.split("- Check: ")[1:]
    results = []
    for block in blocks:
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        if not lines:
            continue
        item = {"check_id": lines[0].strip()}
        for line in lines[1:]:
            if line.startswith("- Description: "):
                item["description"] = line[len("- Description: "):].strip()
            elif line.startswith("- Target State: "):
                item["target_state"] = line[len("- Target State: "):].strip()
            elif line.startswith("- Expected Condition: "):
                item["expected_condition"] = line[len("- Expected Condition: "):].strip()
        results.append(item)
    return results


def load_existing_items(file_path: str) -> List[Dict[str, Any]]:
    path = Path(file_path)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return list(data.values())
    return []


def build_completed_map(items: List[Dict[str, Any]], key_fn, is_completed_fn) -> Dict[str, Dict[str, Any]]:
    result: Dict[str, Dict[str, Any]] = {}
    for item in items or []:
        if not isinstance(item, dict):
            continue
        key = str(key_fn(item) or "").strip()
        if key and is_completed_fn(item):
            result[key] = item
    return result


def print_step_banner(step_name: str, **fields: Any) -> None:
    parts = " | ".join(f"{key}={value}" for key, value in fields.items())
    print(f"[{step_name}] start" + (f" | {parts}" if parts else ""))


def print_step_done(step_name: str, count: int, output_path: str) -> None:
    print(f"[{step_name}] done | items={count} | output={output_path}")


def print_item_event(step: str, key: str, event: str, **kw: Any) -> None:
    extra = " | ".join(f"{name}={value}" for name, value in kw.items() if value is not None)
    print(f"[{step}] {key} {event}" + (f" | {extra}" if extra else ""))