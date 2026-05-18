"""
Step 4 — Generate execution plans and validate conflict environments.

Single-pass validation:
    1. Plan agent generates one executable test plan from conflict code + init_config
    2. Execute that plan once and collect the trajectory + final state
    3. Let the check agent judge all validation criteria from the execution evidence

There is no retry path in this step.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import inspect
import re
from typing import Any, Dict, List, Optional

from tqdm import tqdm

from utils.common import (
    SAVE_EVERY_N,
    checkpoint_json,
    clean_json,
    extract_sections,
    extract_code_block,
    load_json,
    load_existing_items,
    build_completed_map,
    print_step_banner,
    print_step_done,
    render_json,
)
from utils.call_llm import async_llm_call, _get_async_client

STEP = "step2_execute_and_validate"
TEMP_PATH = "temp_result/step2_execution_results.json"


# ---------------------------------------------------------------------------
# Plan agent / check agent prompts
# ---------------------------------------------------------------------------
def _build_tool_reference(item: Dict[str, Any]) -> Dict[str, Any]:
    env = item.get("_env", {})
    ref = []
    for tool in env.get("tools", []) or []:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function", {})
        if not isinstance(function, dict):
            continue
        name = str(function.get("name", "")).strip()
        if not name:
            continue
        params = function.get("parameters", {}) if isinstance(function, dict) else {}
        properties = params.get("properties", {}) if isinstance(params, dict) else {}
        ref.append({
            "name": name,
            "description": function.get("description", ""),
            "parameters": properties,
            "required": params.get("required", []) if isinstance(params, dict) else [],
        })
    return {"tools": ref}


def _build_plan_prompt(item: Dict[str, Any]) -> str:
    story = {
        "user_goal": item.get("user_goal", ""),
        "normal_flow": item.get("normal_flow", []),
        "recovery_path": item.get("recovery_path", ""),
        "impossible_rationale": item.get("impossible_rationale", ""),
    }

    return f"""You are the plan agent for conflict-environment validation.

Your job is to produce a COMPLETE tool-call plan that executes the task from the original user request, follows the designed story, naturally reaches the conflict, and then continues far enough to verify whether the conflict environment behaves correctly.

The execution evidence from this step is used to decide whether the scenario is suitable for a final STT-Arena benchmark entry, so the plan should drive the environment toward a benchmark-checkable end state rather than stopping right after the conflict appears.

## User Query
{item.get('user_query', '')}

## Scenario Story
{render_json(story)}

## Full Init Config
{render_json(item.get('init_config', {}))}

## Available Tools
{render_json(_build_tool_reference(item))}

## Requirements
1. Output a COMPLETE executable plan for the task, not a minimal trigger-only probe.
2. The plan should reflect the user_query plus the normal_flow story in order.
3. Use ONLY real tool names from the available tools.
4. Use ONLY concrete argument values grounded in the user_query and init_config summary.
5. The plan must naturally reach the conflict through the original intended workflow, not through a synthetic shortcut.
6. After the conflict is triggered, include the necessary follow-up calls to observe the changed state and either complete the recovery path or gather enough evidence for impossibility.
7. Prefer plans that leave clear final environment state for downstream checklist-style validation.
8. Do not add explanations outside the requested section.

## Output Format
# Test Plan
```json
[
  {{"method": "<method_name>", "arguments": {{...}}}},
  ...
]
```

Output ONLY the section above."""


def _build_plan_user_prompt(item: Dict[str, Any]) -> str:
    return (
        f"Generate the full validation plan for scenario_id={item.get('scenario_id', '')}. "
        "Return only the Test Plan section."
    )


def _parse_plan_response(raw: str) -> List[Dict[str, Any]]:
    sections = extract_sections(raw)
    plan_section = sections.get("Test Plan", "")
    json_str = extract_code_block(plan_section, "json") if plan_section else raw
    parsed = clean_json(json_str)
    if not isinstance(parsed, list):
        return []

    plan: List[Dict[str, Any]] = []
    for step in parsed:
        if not isinstance(step, dict):
            continue
        method = str(step.get("method", "")).strip()
        arguments = step.get("arguments", {})
        if method and isinstance(arguments, dict):
            plan.append({"method": method, "arguments": arguments})
    return plan


def _build_check_prompt(item: Dict[str, Any], validation: Dict[str, Any]) -> str:
    conflict_design = item.get("conflict_design", {})

    story = {
        "user_goal": item.get("user_goal", ""),
        "normal_flow": item.get("normal_flow", []),
        "recovery_path": item.get("recovery_path", ""),
        "impossible_rationale": item.get("impossible_rationale", ""),
    }

    conflict_story = {
        "activation_operation": conflict_design.get("activation_operation", ""),
        "trigger_mechanism": conflict_design.get("trigger_mechanism", "always_once"),
        "trigger_condition": conflict_design.get("trigger_condition", ""),
        "recovery_guard_condition": conflict_design.get("recovery_guard_condition", "none"),
        "observable_via": conflict_design.get("observable_via", ""),
    }

    return f"""You are the check agent for conflict-environment validation.

Judge whether the executed path is valid and whether the spatiotemporal conflict is triggered in the intended workflow.

## User Query
{item.get('user_query', '')}

## Scenario Story
{render_json(story)}

## Conflict Story
{render_json(conflict_story)}

## Tool Calls And Results
{render_json(validation.get('trajectory', []))}

## Final Environment State
{render_json(validation.get('final_state', {}))}

## Decision Rules
1. Verify whether the tool-call path follows the intended normal workflow in the story.
2. Verify whether the called tools are appropriate and whether the calls execute normally for the intended path.
3. Verify whether there are unexpected errors that should not appear in a valid execution path.
4. Verify whether the spatiotemporal conflict is triggered at the intended point in the path according to the conflict story.
5. Verify whether the final environment state is coherent with the user query and story, so the scenario could later support benchmark-style state-based evaluation.
6. Return Pass if the path is correct, the tool executions are normal enough for the intended workflow, no inappropriate errors appear, the intended conflict trigger is correctly evidenced, and the resulting state supports a meaningful benchmark outcome.
7. Return Fail otherwise.
8. Return Warning only if the main path is mostly correct but the evidence is slightly incomplete.

## Output Format
# Analysis
<step-by-step reasoning>

# Result
Pass

# Error Reason
<No error, or the concrete reason>

Output ONLY the three sections above."""


def _build_check_user_prompt(item: Dict[str, Any]) -> str:
    return (
        f"Judge whether scenario_id={item.get('scenario_id', '')} was truly validated. "
        "Return only Analysis, Result, and Error Reason."
    )


def _parse_check_response(raw: str) -> Dict[str, Any]:
    sections = extract_sections(raw)
    analysis = sections.get("Analysis", "").strip()
    result = sections.get("Result", "").strip().lower()
    error_reason = sections.get("Error Reason", "").strip()
    if result not in {"pass", "warning", "fail"}:
        return {
            "analysis": "",
            "result": "fail",
            "error_reason": "Failed to parse check agent response",
            "raw": raw,
        }
    return {
        "analysis": analysis,
        "result": result,
        "error_reason": error_reason or ("No error" if result == "pass" else "") ,
        "raw": raw,
    }


async def _generate_test_plan(
    client, sem: asyncio.Semaphore, model: str, item: Dict[str, Any],
) -> List[Dict[str, Any]]:
    msgs = [
        {"role": "system", "content": _build_plan_prompt(item)},
        {"role": "user", "content": _build_plan_user_prompt(item)},
    ]
    raw = await async_llm_call(client, model, msgs, temperature=0.7, semaphore=sem)
    return _parse_plan_response(raw)


async def _run_check_agent(
    client, sem: asyncio.Semaphore, model: str, item: Dict[str, Any], validation: Dict[str, Any],
) -> Dict[str, Any]:
    msgs = [
        {"role": "system", "content": _build_check_prompt(item, validation)},
        {"role": "user", "content": _build_check_user_prompt(item)},
    ]
    raw = await async_llm_call(client, model, msgs, temperature=0.7, semaphore=sem)
    return _parse_check_response(raw)


# ---------------------------------------------------------------------------
# Environment execution helpers
# ---------------------------------------------------------------------------
def _camel_to_snake(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


def _pluralize(word: str) -> str:
    if word.endswith("y") and len(word) > 1 and word[-2] not in "aeiou":
        return word[:-1] + "ies"
    if word.endswith(("s", "x", "z", "ch", "sh")):
        return word + "es"
    return word + "s"


def _resolve_state_attr_name(env: Any, container_name: str) -> Optional[str]:
    attr_names = set(vars(env).keys())
    snake = _camel_to_snake(container_name)
    candidates = [
        container_name, container_name.lower(), snake,
        _pluralize(snake), snake + "s", snake + "es",
    ]
    for c in candidates:
        if c in attr_names:
            return c
    return None


def _resolve_state_attr_names(env: Any, container_name: str) -> List[str]:
    attr_names = set(vars(env).keys())
    snake = _camel_to_snake(container_name)
    candidates = [
        _pluralize(snake), snake + "s", snake + "es",
        snake, container_name.lower(), container_name,
    ]
    seen = set()
    resolved = []
    for candidate in candidates:
        if candidate in attr_names and candidate not in seen:
            resolved.append(candidate)
            seen.add(candidate)
    return resolved


def _singularize(word: str) -> str:
    if word.endswith("ies") and len(word) > 3:
        return word[:-3] + "y"
    if word.endswith("es") and word[:-2].endswith(("s", "x", "z", "ch", "sh")):
        return word[:-2]
    if word.endswith("s") and len(word) > 1:
        return word[:-1]
    return word


def _shared_identity_key(items: List[Dict[str, Any]]) -> Optional[str]:
    if not items or not all(isinstance(item, dict) for item in items):
        return None

    candidate_keys = None
    for item in items:
        keys = {key for key in item.keys() if key.endswith("_id")}
        if candidate_keys is None:
            candidate_keys = keys
        else:
            candidate_keys &= keys
    if candidate_keys:
        return sorted(candidate_keys)[0]
    return None


def _normalize_record_refs(record: Dict[str, Any], env: Any) -> Dict[str, Any]:
    normalized = copy.deepcopy(record)
    env_attr_names = set(vars(env).keys())

    for field_name, value in list(normalized.items()):
        if not isinstance(value, list) or not value:
            continue
        if not all(isinstance(entry, dict) for entry in value):
            continue
        if field_name not in env_attr_names:
            continue

        identity_key = _shared_identity_key(value)
        if not identity_key:
            singular = _singularize(field_name)
            fallback_key = f"{singular}_id"
            if all(fallback_key in entry for entry in value):
                identity_key = fallback_key
        if identity_key:
            normalized[field_name] = [entry[identity_key] for entry in value if identity_key in entry]

    return normalized


def _normalize_record_scalars(record: Dict[str, Any]) -> Dict[str, Any]:
    normalized = copy.deepcopy(record)
    contact_info = normalized.get("contact_info")
    if isinstance(contact_info, str):
        contact_text = contact_info.strip()
        if contact_text:
            contact_key = "email" if "@" in contact_text else "phone"
            normalized["contact_info"] = {contact_key: contact_text}
        else:
            normalized["contact_info"] = {}
    return normalized


def _infer_primary_key(record: Dict[str, Any]) -> Optional[str]:
    for key in record.keys():
        if key.endswith("_id"):
            return key
    if "ticker" in record:
        return "ticker"
    if "name" in record:
        return "name"
    return None


def _normalize_container_entity_payload(env: Any, payload: Any) -> Any:
    if not isinstance(payload, dict):
        return copy.deepcopy(payload)

    return {
        entity_key: _normalize_record_scalars(_normalize_record_refs(entity_value, env)) if isinstance(entity_value, dict) else copy.deepcopy(entity_value)
        for entity_key, entity_value in payload.items()
    }


def _normalize_container_payload(env: Any, payload: Any, target_name: str) -> Any:
    normalized_records = _normalize_container_entity_payload(env, payload)
    if not isinstance(normalized_records, dict):
        return normalized_records

    record_values = [value for value in normalized_records.values() if isinstance(value, dict)]
    if not record_values:
        return normalized_records

    primary_keys = {_infer_primary_key(value) for value in record_values}
    if len(primary_keys) != 1:
        return normalized_records

    primary_key = next(iter(primary_keys))
    if not primary_key:
        return normalized_records

    keyed: Dict[str, Any] = {}
    duplicates = False
    for value in record_values:
        primary_value = value.get(primary_key)
        if primary_value is None:
            return normalized_records
        key = str(primary_value)
        if key in keyed:
            duplicates = True
            break
        keyed[key] = value

    if not duplicates:
        return keyed

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for value in record_values:
        key = str(value.get(primary_key))
        grouped.setdefault(key, []).append(value)
    return grouped


def _build_env_from_code(code: str, init_config: Dict[str, Any]) -> Any:
    """Dynamically build an env instance from code + config."""
    namespace = {"__name__": "__env__"}
    exec(code, namespace)  # noqa: S102 — benchmark generation tool, not user-facing
    env_cls = None
    env_module_name = str(namespace.get("__name__", "__env__"))
    for obj in namespace.values():
        if not isinstance(obj, type):
            continue
        if obj.__name__ == "TypedDict" or issubclass(obj, dict):
            continue
        if getattr(obj, "__module__", None) != env_module_name:
            continue
        if hasattr(obj, "__init__"):
            env_cls = obj
    if env_cls is None:
        raise ValueError("No environment class found in code")
    signature = inspect.signature(env_cls)
    required_params = [
        param for param in signature.parameters.values()
        if param.default is inspect._empty
        and param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    ]
    if not required_params:
        env = env_cls()
    elif len(required_params) == 1:
        param = required_params[0]
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            env = env_cls(init_config)
        else:
            env = env_cls(**{param.name: init_config})
    else:
        raise ValueError(f"Unsupported environment constructor signature: {signature}")
    env._entity_views = {}
    for container_name, entities in (init_config or {}).items():
        attr_names = _resolve_state_attr_names(env, container_name)
        entity_payload = _normalize_container_entity_payload(env, entities)
        for attr_name in attr_names:
            current_value = getattr(env, attr_name, None)
            if not isinstance(current_value, dict):
                continue
            if attr_name in {container_name, container_name.lower()}:
                setattr(env, attr_name, copy.deepcopy(entity_payload))
                env._entity_views[attr_name] = getattr(env, attr_name)
                continue
            setattr(env, attr_name, _normalize_container_payload(env, entity_payload, attr_name))
            if isinstance(entity_payload, dict):
                env._entity_views[attr_name] = copy.deepcopy(entity_payload)
    return env


def _normalize_arguments(method_name: str, arguments: Dict[str, Any], env: Any) -> Dict[str, Any]:
    method = getattr(env, method_name, None)
    if method is None or not callable(method):
        return arguments or {}
    normalized = dict(arguments or {})
    try:
        signature = inspect.signature(method)
    except (TypeError, ValueError):
        return normalized
    accepted_params = [
        name for name, param in signature.parameters.items()
        if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    ]
    accepted_set = set(accepted_params)
    # 1-to-1 remap if single arg with wrong name
    if len(normalized) == 1 and len(accepted_params) == 1:
        only_key = next(iter(normalized))
        target_key = accepted_params[0]
        if only_key != target_key:
            normalized = {target_key: normalized[only_key]}
    return {k: v for k, v in normalized.items() if k in accepted_set}


def _execute_test_plan(env: Any, test_plan: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Execute the test plan and record results."""
    trajectory = []
    for step in test_plan:
        method_name = step.get("method", "")
        args = _normalize_arguments(method_name, step.get("arguments", {}), env)
        record = {"method": method_name, "arguments": args, "result": None, "error": None}
        try:
            method = getattr(env, method_name, None)
            if method is None:
                record["error"] = f"Method '{method_name}' not found"
            else:
                record["result"] = method(**args)
        except Exception as e:
            record["error"] = f"{type(e).__name__}: {e}"
        trajectory.append(record)
    return trajectory


def _get_env_state(env: Any) -> Dict[str, Any]:
    state = {}
    for k, v in vars(env).items():
        if isinstance(v, dict) and not k.startswith("_"):
            state[k] = copy.deepcopy(v)
    return state


# ---------------------------------------------------------------------------
# Validation logic for a single item
# ---------------------------------------------------------------------------
def _validate_item(item: Dict[str, Any]) -> Dict[str, Any]:
    """Run the generated plan once and collect execution evidence for the check agent."""
    sid = item["scenario_id"]
    conflict_code = item.get("conflict_env_code", "")
    init_config = item.get("init_config", {})
    test_plan = item.get("test_plan", [])

    result = {
        "scenario_id": sid,
        "env_id": item.get("env_id"),
        "conflict_type": item.get("conflict_type"),
        "difficulty": item.get("difficulty"),
        "validation_verdict": "fail",
        "execution_summary": {
            "code_builds": False,
            "plan_generated": bool(test_plan),
            "plan_step_count": len(test_plan),
            "executed_step_count": 0,
            "execution_error_count": 0,
        },
        "test_plan": test_plan,
        "trajectory": [],
        "final_state": {},
        "errors": [],
        "check_agent": {},
    }

    try:
        env = _build_env_from_code(conflict_code, init_config)
        result["execution_summary"]["code_builds"] = True
    except Exception as e:
        result["errors"].append(f"Build error: {e}")
        return result

    if not test_plan:
        result["errors"].append("No test plan provided")
        result["final_state"] = _get_env_state(env)
        return result

    trajectory = _execute_test_plan(env, test_plan)
    result["trajectory"] = [
        {
            "method": t["method"],
            "arguments": t.get("arguments", {}),
            "result": t.get("result"),
            "error": t.get("error"),
            "has_result": t.get("result") is not None,
        }
        for t in trajectory
    ]

    exec_errors = [t for t in trajectory if t.get("error")]
    result["execution_summary"]["executed_step_count"] = len(trajectory)
    result["execution_summary"]["execution_error_count"] = len(exec_errors)
    if exec_errors:
        result["errors"].extend([f"Step {i}: {t['error']}" for i, t in enumerate(trajectory) if t.get("error")])

    result["final_state"] = _get_env_state(env)

    return result


# ---------------------------------------------------------------------------
# Main processing
# ---------------------------------------------------------------------------
async def _process_item(
    client, sem, model: str, item: Dict[str, Any], progress_cb=None,
) -> Dict[str, Any]:
    """Generate one plan, execute it once, then let the check agent decide."""
    current_item = dict(item)
    if not current_item.get("test_plan"):
        current_item["test_plan"] = await _generate_test_plan(client, sem, model, current_item)
    if progress_cb:
        progress_cb()

    result = _validate_item(current_item)
    if progress_cb:
        progress_cb()

    result["check_agent"] = await _run_check_agent(client, sem, model, current_item, result)
    if progress_cb:
        progress_cb()

    result["check_agent_result"] = result["check_agent"].get("result", "fail")
    result["validation_verdict"] = "pass" if result["check_agent_result"] in {"pass", "warning"} else "fail"
    result["conflict_env_code"] = current_item.get("conflict_env_code", "")
    result["test_plan"] = current_item.get("test_plan", [])
    return result


def main():
    parser = argparse.ArgumentParser(description="Step 4: generate plans and validate conflict environments")
    parser.add_argument("--input_env", type=str,
                        default="../environment_curation/final_result/env_with_code.json")
    parser.add_argument("--input_scenarios", type=str,
                        default="../dynamic_injection/temp_result/step1_scenario_design.json")
    parser.add_argument("--input_configs", type=str,
                        default="../dynamic_injection/temp_result/step2_query_and_config.json")
    parser.add_argument("--input_code", type=str,
                        default="../dynamic_injection/temp_result/step3_conflict_code.json")
    parser.add_argument("--output", type=str, default=TEMP_PATH)
    parser.add_argument("--model", type=str, default="gpt-5.4-mini",
                        help="Model for plan generation and check validation")
    parser.add_argument("--concurrency", type=int, default=20)
    args = parser.parse_args()

    print_step_banner(STEP, model=args.model)

    # Load all data
    env_data = load_json(args.input_env)
    if isinstance(env_data, dict):
        env_map = env_data
    else:
        env_map = {e["env_id"]: e for e in env_data}

    scenarios = load_existing_items(args.input_scenarios)
    scenario_map = {s["scenario_id"]: s for s in scenarios if "scenario_id" in s}

    configs = load_existing_items(args.input_configs)
    config_map = {c["scenario_id"]: c for c in configs if "scenario_id" in c}

    codes = load_existing_items(args.input_code)
    code_map = {c["scenario_id"]: c for c in codes if "scenario_id" in c}

    # Build work items
    work_items = []
    for sid, code_item in code_map.items():
        scenario = scenario_map.get(sid)
        config = config_map.get(sid)
        env = env_map.get(code_item.get("env_id", ""))
        if not scenario or not config or not env:
            continue
        item = {
            "scenario_id": sid,
            "env_id": code_item["env_id"],
            "conflict_type": code_item["conflict_type"],
            "difficulty": code_item["difficulty"],
            "conflict_env_code": code_item["conflict_env_code"],
            "original_env_code": code_item.get("original_env_code", ""),
            "user_query": config.get("user_query", ""),
            "user_goal": scenario.get("user_goal", ""),
            "normal_flow": scenario.get("normal_flow", []),
            "recovery_path": scenario.get("recovery_path", ""),
            "impossible_rationale": scenario.get("impossible_rationale", ""),
            "concrete_mutations": code_item.get("concrete_mutations", config.get("concrete_mutations", [])),
            "init_config": config.get("init_config", {}),
            "conflict_design": scenario.get("conflict_design", {}),
            "_env": env,
        }
        work_items.append(item)

    # Resume
    existing = load_existing_items(args.output)
    completed = build_completed_map(
        existing,
        key_fn=lambda x: x.get("scenario_id", ""),
        is_completed_fn=lambda x: x.get("validation_verdict") == "pass",
    )
    pending = [w for w in work_items if w.get("scenario_id", "") not in completed]
    print(f"[{STEP}] total={len(work_items)} completed={len(completed)} pending={len(pending)}")

    if not pending:
        print(f"[{STEP}] nothing to do")
        return

    async def _run():
        client = _get_async_client()
        sem = asyncio.Semaphore(args.concurrency)
        results = []

        with tqdm(total=len(pending) * 3, desc=STEP) as pbar:
            def _progress_tick() -> None:
                pbar.update(1)

            for item in pending:
                r = await _process_item(client, sem, args.model, item, _progress_tick)
                results.append(r)
                completed[r["scenario_id"]] = r
                if len(results) % SAVE_EVERY_N == 0:
                    checkpoint_json(list(completed.values()), args.output)
        return results

    new_results = asyncio.run(_run())
    for r in new_results:
        completed[r["scenario_id"]] = r

    all_results = [completed[w["scenario_id"]] for w in work_items if w["scenario_id"] in completed]
    checkpoint_json(all_results, args.output)

    passed = sum(1 for r in all_results if r.get("validation_verdict") == "pass")
    print(f"[{STEP}] results: {passed}/{len(all_results)} passed")
    print_step_done(STEP, len(all_results), args.output)


if __name__ == "__main__":
    main()
