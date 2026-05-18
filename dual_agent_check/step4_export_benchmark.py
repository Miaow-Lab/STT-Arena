"""Step 4 -- Export final benchmark in stt-arena-compatible format."""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List

from utils.common import DIFFICULTY_LEVELS, load_existing_items, load_json, print_step_banner, print_step_done
from utils.process_file import save_file

STEP = "step4_export_benchmark"
OUTPUT_PATH = "final_result/benchmark.json"


def _normalize_check_item_text(item: Dict[str, Any], index: int) -> str:
    description = str(item.get("description", "")).strip()
    if description:
        return description
    expected_condition = str(item.get("expected_condition", "")).strip()
    target_state = str(item.get("target_state", "")).strip() or f"condition {index}"
    if expected_condition:
        return f"Has {target_state} satisfied {expected_condition}?"
    return f"Has condition {index} been satisfied?"


def _build_check_functions_from_legacy(
    checklist_items: List[Dict[str, Any]], function_code: str
) -> List[Dict[str, str]]:
    if not function_code or not checklist_items:
        return []

    wrapped: List[Dict[str, str]] = []
    for index, item in enumerate(checklist_items, 1):
        description = _normalize_check_item_text(item, index)
        check_id = str(item.get("check_id", f"cc_{index}")).strip() or f"cc_{index}"
        wrapper_code = (
            "def check_func(final_state):\n"
            "    env = type('Env', (), final_state)()\n"
            "    result = check_conflict(env)\n"
            "    if not isinstance(result, dict):\n"
            "        return False\n"
            f"    target_check_id = {json.dumps(check_id)}\n"
            "    for detail in result.get('details', []):\n"
            "        if isinstance(detail, dict) and detail.get('check_id') == target_check_id:\n"
            "            return bool(detail.get('passed'))\n"
            "    return False\n\n"
            f"{function_code.strip()}"
        )
        wrapped.append({"check_item": description, "function_code": wrapper_code})
    return wrapped


def _build_check_functions(
    checklist_items: List[Dict[str, Any]],
    check_functions: Any,
    legacy_function_code: str = "",
) -> List[Dict[str, str]]:
    if isinstance(check_functions, list) and check_functions:
        built: List[Dict[str, str]] = []
        for index, item in enumerate(check_functions, 1):
            if not isinstance(item, dict):
                continue
            function_code = str(item.get("function_code", "")).strip()
            if not function_code:
                continue
            if index - 1 < len(checklist_items):
                check_item = _normalize_check_item_text(checklist_items[index - 1], index)
            else:
                check_item = str(item.get("check_item", "")).strip() or f"Has condition {index} been satisfied?"
            built.append({"check_item": check_item, "function_code": function_code})
        if built:
            return built
    return _build_check_functions_from_legacy(checklist_items, legacy_function_code)


def _as_string_list(value: Any) -> List[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _build_user_model(user_query: str, environment_summary: str, checklist: List[str], profile: Dict[str, Any]) -> Dict[str, Any]:
    persona = str(profile.get("persona", "")).strip()
    if not persona:
        persona_name = str(profile.get("persona_name", "")).strip()
        persona_background = str(profile.get("persona_background", "")).strip()
        persona = f"{persona_name}. {persona_background}".strip(". ")

    context = str(profile.get("context", "")).strip() or environment_summary
    tone = str(profile.get("tone", "")).strip() or str(profile.get("communication_style", "")).strip()
    if tone and not any(ch in tone for ch in ".?!"):
        tone = f"Be {tone}."

    known_facts = _as_string_list(profile.get("known_facts"))
    if not known_facts:
        known_facts = _as_string_list(profile.get("key_preferences"))[:3]

    withheld = _as_string_list(profile.get("withhold_until_asked"))
    if not withheld:
        withheld = list((profile.get("clarification_responses") or {}).keys())

    fidelity_rules = _as_string_list(profile.get("fidelity_rules"))
    if not fidelity_rules:
        fidelity_rules = [
            "Never invent new IDs, entities, or state not grounded in the benchmark entry.",
            "Only use facts supported by the provided benchmark payload.",
        ]

    helpfulness_rules = _as_string_list(profile.get("helpfulness_rules"))
    if not helpfulness_rules:
        helpfulness_rules = [
            "Provide the minimum clarification needed when asked.",
            "Do not volunteer hidden conflict information unless directly queried.",
        ]

    return {
        "enabled": True,
        "config": {
            "task_goal": str(profile.get("task_goal", "")).strip() or user_query,
            "persona": persona,
            "context": context,
            "tone": tone or "Be cooperative, concise, and grounded in the available facts.",
            "known_facts": known_facts,
            "withhold_until_asked": withheld,
            "fidelity_rules": fidelity_rules,
            "helpfulness_rules": helpfulness_rules,
            "fallback_response": str(profile.get("fallback_response", "")).strip() or "Could you clarify which part of the process or which information you need?",
            "decline_cancel_response": str(profile.get("decline_cancel_response", "")).strip() or "Please keep trying to complete the task compliantly if a valid workaround exists.",
            "completion_signal": "###STOP###",
            "keep_goal_until_blocker_confirmed": True,
            "user_query": user_query,
            "task": user_query,
            "checklist": checklist,
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Step 4: export benchmark")
    parser.add_argument("--input_env", type=str, default="../environment_curation/final_result/env_with_code.json")
    parser.add_argument("--input_scenarios", type=str, default="../dynamic_injection/temp_result/step1_scenario_design.json")
    parser.add_argument("--input_configs", type=str, default="../dynamic_injection/temp_result/step2_query_and_config.json")
    parser.add_argument("--input_code", type=str, default="../dynamic_injection/temp_result/step3_conflict_code.json")
    parser.add_argument("--input_profiles", type=str, default="../dynamic_injection/temp_result/step4_user_profiles.json")
    parser.add_argument("--input_evaluation", type=str, default="temp_result/step1_evaluation.json")
    parser.add_argument("--input_consistency", type=str, default="temp_result/step3_consistency_check.json")
    parser.add_argument("--output", type=str, default=OUTPUT_PATH)
    args = parser.parse_args()

    print_step_banner(STEP)

    env_data = load_json(args.input_env)
    env_map = env_data if isinstance(env_data, dict) else {item["env_id"]: item for item in (env_data or [])}
    scenario_map = {item["scenario_id"]: item for item in load_existing_items(args.input_scenarios) if "scenario_id" in item}
    config_map = {item["scenario_id"]: item for item in load_existing_items(args.input_configs) if "scenario_id" in item}
    code_map = {item["scenario_id"]: item for item in load_existing_items(args.input_code) if "scenario_id" in item}
    evaluation_map = {item["scenario_id"]: item for item in load_existing_items(args.input_evaluation) if "scenario_id" in item}
    profile_map = {item["scenario_id"]: item.get("user_profile", {}) for item in load_existing_items(args.input_profiles) if "scenario_id" in item}
    passed_ids = {
        item["scenario_id"]
        for item in load_existing_items(args.input_consistency)
        if item.get("verdict") == "pass" and item.get("scenario_id")
    }

    benchmark = []
    task_index = 1
    for scenario_id in sorted(passed_ids):
        evaluation = evaluation_map.get(scenario_id)
        config = config_map.get(scenario_id)
        code = code_map.get(scenario_id)
        scenario = scenario_map.get(scenario_id)
        if not evaluation or not config or not code or not scenario:
            continue
        env = env_map.get(config.get("env_id", ""), {})
        difficulty = evaluation.get("difficulty", "")
        task_solvable = DIFFICULTY_LEVELS.get(difficulty, {}).get("task_solvable", True)
        conflict_checklist = evaluation.get("conflict_checklist", []) if isinstance(evaluation.get("conflict_checklist", []), list) else []
        checklist_items = [
            _normalize_check_item_text(item, index)
            for index, item in enumerate(conflict_checklist, 1)
            if isinstance(item, dict)
        ]
        benchmark_item = {
            "task_id": f"task_{task_index:03d}",
            "difficulty": difficulty,
            "conflict_type": evaluation.get("conflict_type", ""),
            "env_class_name": env.get("env_class_name", ""),
            "env_code": code.get("conflict_env_code", ""),
            "init_config": config.get("init_config", {}),
            "tools": env.get("tools", []),
            "user_query": config.get("user_query", ""),
            "check_type": "check_functions" if task_solvable else "impossible_task_judge",
            "checklist": checklist_items,
            "check_functions": _build_check_functions(
                conflict_checklist,
                evaluation.get("conflict_check_functions", []),
                evaluation.get("conflict_check_function", ""),
            ) if task_solvable else [],
            "task_solvable": task_solvable,
            "user_model": _build_user_model(
                config.get("user_query", ""),
                env.get("environment_summary", ""),
                checklist_items,
                profile_map.get(scenario_id, {}),
            ),
        }
        if not task_solvable:
            benchmark_item["impossible_rationale"] = scenario.get("impossible_rationale", "")
        benchmark.append(benchmark_item)
        task_index += 1

    save_file(args.output, benchmark)
    print_step_done(STEP, len(benchmark), args.output)


if __name__ == "__main__":
    main()