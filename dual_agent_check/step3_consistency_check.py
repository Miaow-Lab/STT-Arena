"""
Step 6 — Cross-artifact consistency check.

Validates coherence across ALL pipeline artifacts before final export.
Two-phase approach:
  Phase A — Programmatic structural checks (fast, deterministic)
  Phase B — LLM semantic coherence scoring (catches subtle mismatches)

Flags items that fail critical checks so they can be excluded from the final
benchmark or sent back for regeneration.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

from utils.common import (
    CONFLICT_TAXONOMY,
    DIFFICULTY_LEVELS,
    SAVE_EVERY_N,
    checkpoint_json,
    clean_json,
    extract_sections,
    load_json,
    load_existing_items,
    build_completed_map,
    print_step_banner,
    print_step_done,
    print_item_event,
    render_json,
)
from utils.call_llm import async_llm_call, _get_async_client

STEP = "step3_consistency_check"
TEMP_PATH = "temp_result/step3_consistency_check.json"

# A scenario must score 1.0 on structural checks to proceed
STRUCTURAL_PASS_THRESHOLD = 1.0


# ═══════════════════════════════════════════════════════════════════════════
# Phase A — Programmatic structural checks
# ═══════════════════════════════════════════════════════════════════════════

def _check_entity_consistency(item: Dict[str, Any]) -> Tuple[bool, str]:
    """Verify entity IDs in concrete_mutations exist in init_config."""
    init_config = item.get("init_config", {})
    mutations = item.get("concrete_mutations", [])
    if not mutations:
        return False, "no concrete_mutations found"

    missing = []
    for mut in mutations:
        container = mut.get("state_container", "")
        entity_id = mut.get("entity_id", "")
        # Check if the container exists in init_config at top level
        cfg_container = init_config.get(container, {})
        if isinstance(cfg_container, dict) and entity_id and entity_id not in str(cfg_container):
            missing.append(f"{container}.{entity_id}")
        elif isinstance(cfg_container, list):
            found = any(entity_id in str(entry) for entry in cfg_container)
            if not found:
                missing.append(f"{container}.{entity_id}")

    if missing:
        return False, f"entities not found in init_config: {missing}"
    return True, "ok"


def _check_mutation_old_values(item: Dict[str, Any]) -> Tuple[bool, str]:
    """Verify old_value in mutations roughly matches init_config state."""
    init_config = item.get("init_config", {})
    mutations = item.get("concrete_mutations", [])
    if not mutations:
        return True, "no mutations to check"

    init_str = json.dumps(init_config, ensure_ascii=False)
    mismatches = []
    for mut in mutations:
        old_val = mut.get("old_value")
        if old_val is None:
            continue
        old_str = str(old_val)
        # Allow fuzzy match: the old_value should appear somewhere in init_config
        if old_str not in init_str and old_str.lower() not in init_str.lower():
            mismatches.append(f"{mut.get('field','?')}: old_value={old_str!r} not in config")

    if mismatches:
        return False, "; ".join(mismatches[:3])
    return True, "ok"


def _check_checklist_well_formed(item: Dict[str, Any]) -> Tuple[bool, str]:
    """Verify checklists have required fields and reasonable count."""
    difficulty = item.get("difficulty", "")
    is_solvable = DIFFICULTY_LEVELS.get(difficulty, {}).get("task_solvable", True)

    conflict_cl = item.get("conflict_checklist", [])
    static_cl = item.get("static_checklist", [])

    issues = []
    if not conflict_cl:
        issues.append("conflict_checklist is empty")
    elif len(conflict_cl) < 2:
        issues.append(f"conflict_checklist too short ({len(conflict_cl)} items)")

    if is_solvable and not static_cl:
        issues.append("solvable scenario missing static_checklist")

    # Check each item has required keys
    for cl_name, cl_items in [("static", static_cl), ("conflict", conflict_cl)]:
        for ci in cl_items:
            if not ci.get("check_id"):
                issues.append(f"{cl_name} checklist item missing check_id")
                break
            if not ci.get("description"):
                issues.append(f"{cl_name} checklist item {ci['check_id']} missing description")
                break
            description = str(ci.get("description", "")).strip()
            if description and not description.startswith("Has "):
                issues.append(f"{cl_name} checklist item {ci['check_id']} description must start with 'Has '")
                break

    if issues:
        return False, "; ".join(issues)
    return True, "ok"


def _check_trigger_design_well_formed(item: Dict[str, Any]) -> Tuple[bool, str]:
    """Verify the new condition-based trigger design is present and coherent."""
    conflict_design = item.get("conflict_design", {}) or {}
    trigger_mechanism = str(conflict_design.get("trigger_mechanism", "")).strip()
    trigger_condition = str(conflict_design.get("trigger_condition", "")).strip()
    recovery_guard_condition = str(conflict_design.get("recovery_guard_condition", "")).strip()

    valid_mechanisms = {"always_once", "conditional_guarded"}
    if trigger_mechanism not in valid_mechanisms:
        return False, f"invalid trigger_mechanism: {trigger_mechanism!r}"
    if not trigger_condition:
        return False, "trigger_condition is empty"
    if trigger_mechanism == "always_once" and not recovery_guard_condition:
        return False, "always_once trigger missing recovery_guard_condition placeholder"
    if trigger_mechanism == "conditional_guarded" and recovery_guard_condition.lower() in {"", "none"}:
        return False, "conditional_guarded trigger missing recovery_guard_condition"
    return True, "ok"


def _check_code_artifacts(item: Dict[str, Any]) -> Tuple[bool, str]:
    """Verify required code artifacts exist."""
    difficulty = item.get("difficulty", "")
    is_solvable = DIFFICULTY_LEVELS.get(difficulty, {}).get("task_solvable", True)

    issues = []
    if not item.get("conflict_env_code"):
        issues.append("conflict_env_code is empty")

    if is_solvable:
        static_checklist = item.get("static_checklist", []) if isinstance(item.get("static_checklist", []), list) else []
        conflict_checklist = item.get("conflict_checklist", []) if isinstance(item.get("conflict_checklist", []), list) else []
        static_check_functions = item.get("static_check_functions", []) if isinstance(item.get("static_check_functions", []), list) else []
        conflict_check_functions = item.get("conflict_check_functions", []) if isinstance(item.get("conflict_check_functions", []), list) else []

        if not static_check_functions:
            issues.append("solvable scenario missing static_check_functions")
        elif len(static_check_functions) != len(static_checklist):
            issues.append("static checklist/function count mismatch")

        if not conflict_check_functions:
            issues.append("solvable scenario missing conflict_check_functions")
        elif len(conflict_check_functions) != len(conflict_checklist):
            issues.append("conflict checklist/function count mismatch")

    if issues:
        return False, "; ".join(issues)
    return True, "ok"


def _check_query_init_config_alignment(item: Dict[str, Any]) -> Tuple[bool, str]:
    """Basic check: user_query mentions at least one entity/value from init_config."""
    query = item.get("user_query", "").lower()
    init_config = item.get("init_config", {})
    if not query or not init_config:
        return False, "missing user_query or init_config"

    init_str = json.dumps(init_config, ensure_ascii=False).lower()
    # Extract potential entity mentions (word tokens > 3 chars from init_config values)
    tokens = set(re.findall(r'[a-z0-9_\-]{3,}', init_str))
    overlap = [t for t in tokens if t in query]

    if not overlap:
        return False, "user_query shares no entity/value tokens with init_config"
    return True, f"shared tokens: {len(overlap)}"


# Collect all structural checks
STRUCTURAL_CHECKS = [
    ("entity_consistency", _check_entity_consistency),
    ("mutation_old_values", _check_mutation_old_values),
    ("checklist_well_formed", _check_checklist_well_formed),
    ("trigger_design_well_formed", _check_trigger_design_well_formed),
    ("code_artifacts", _check_code_artifacts),
    ("query_config_alignment", _check_query_init_config_alignment),
]


def run_structural_checks(item: Dict[str, Any]) -> Dict[str, Any]:
    """Run all structural checks, return summary."""
    results = {}
    passed = 0
    total = len(STRUCTURAL_CHECKS)

    for name, fn in STRUCTURAL_CHECKS:
        ok, msg = fn(item)
        results[name] = {"passed": ok, "message": msg}
        if ok:
            passed += 1

    return {
        "checks": results,
        "score": passed / total if total > 0 else 0,
        "passed": passed,
        "total": total,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Phase B — LLM semantic coherence check
# ═══════════════════════════════════════════════════════════════════════════

def _build_semantic_check_prompt(item: Dict[str, Any]) -> str:
    conflict_desc = CONFLICT_TAXONOMY.get(item.get("conflict_type", ""), "unknown")
    conflict_design = item.get("conflict_design", {})
    story = {
        "user_goal": item.get("user_goal", ""),
        "normal_flow": item.get("normal_flow", []),
        "recovery_path": item.get("recovery_path", ""),
        "impossible_rationale": item.get("impossible_rationale", ""),
    }

    checklist_text = ""
    for cl in item.get("conflict_checklist", []):
        checklist_text += f"  - {cl.get('check_id','')}: {cl.get('description','')}\n"
    for cl in item.get("static_checklist", []):
        checklist_text += f"  - {cl.get('check_id','')}: {cl.get('description','')}\n"

    return f"""You are a benchmark quality auditor. Judge whether this scenario is INTERNALLY CONSISTENT across all artifacts.

## Scenario ID: {item.get("scenario_id","")}

## Story
{render_json(story)}

## User Query
{item.get("user_query", "")}

## Full Init Config
{render_json(item.get("init_config", {}))}

## Conflict Type: {item.get("conflict_type","")} — {conflict_desc}
## Difficulty: {item.get("difficulty","")}

## Concrete Mutations
{render_json(item.get("concrete_mutations", []))}

## Conflict Design
{render_json(conflict_design)}

## Evaluation Checklists
{checklist_text}

## Your Job
Check whether the artifacts are mutually consistent. Focus on concrete contradictions, missing links, or implausible transitions.

You must judge at least these dimensions:
- Query–Config Coherence: does the user_query match the entities, values, dates, IDs, and constraints in init_config?
- Story–Query Alignment: do user_goal, normal_flow, and recovery/impossible path actually support the user_query?
- Conflict–Mutation Alignment: do the concrete_mutations and conflict_design really implement the claimed conflict semantics?
- Checklist Coverage: do the evaluation checklists test the key success/failure conditions implied by the query and story?
- Difficulty Consistency: is the scenario complexity and recovery/impossibility behavior consistent with the labeled difficulty?
- Overall Narrative Consistency: do all artifacts tell one coherent story without contradictions?

Treat a contradiction as fatal when it would make the benchmark invalid or misleading.

## Output Rules
- Do NOT score.
- Do NOT summarize vaguely.
- Return `pass` only if there are no fatal consistency issues.
- Return `fail` if any fatal issue exists.
- Keep each issue concrete and artifact-grounded.

## Output Format (strict JSON only)
```json
{{
    "verdict": "pass" | "fail",
    "checks": {{
        "query_config_coherence": {{"passed": true, "reason": "..."}},
        "story_query_alignment": {{"passed": true, "reason": "..."}},
        "conflict_mutation_alignment": {{"passed": true, "reason": "..."}},
        "checklist_coverage": {{"passed": true, "reason": "..."}},
        "difficulty_consistency": {{"passed": true, "reason": "..."}},
        "narrative_consistency": {{"passed": true, "reason": "..."}}
    }},
    "fatal_issues": ["<issue1>", ...],
    "minor_issues": ["<issue1>", ...],
    "suggestions": ["<suggestion1>", ...]
}}
```"""


def _build_semantic_user_prompt(item: Dict[str, Any]) -> str:
    return f"Audit scenario_id={item.get('scenario_id', '')} and return only the JSON result."


async def _run_semantic_check(
    client, sem, model: str, item: Dict[str, Any]
) -> Dict[str, Any]:
    """Run LLM semantic coherence check for one item."""
    messages = [
        {"role": "system", "content": _build_semantic_check_prompt(item)},
        {"role": "user", "content": _build_semantic_user_prompt(item)},
    ]
    raw = await async_llm_call(client, model, messages, temperature=0.7, semaphore=sem)
    parsed = clean_json(raw)

    if not isinstance(parsed, dict) or "verdict" not in parsed:
        return {
            "verdict": "fail",
            "checks": {},
            "fatal_issues": ["Failed to parse LLM response"],
            "minor_issues": [],
            "suggestions": [],
        }

    return {
        "verdict": parsed.get("verdict", "fail"),
        "checks": parsed.get("checks", {}),
        "fatal_issues": parsed.get("fatal_issues", []),
        "minor_issues": parsed.get("minor_issues", []),
        "suggestions": parsed.get("suggestions", []),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Process item: structural + semantic
# ═══════════════════════════════════════════════════════════════════════════

async def _process_item(
    client, sem, model: str, item: Dict[str, Any], skip_semantic: bool
) -> Dict[str, Any]:
    sid = item["scenario_id"]

    # Phase A: structural
    structural = run_structural_checks(item)

    # Phase B: semantic (optional)
    semantic: Dict[str, Any] = {}
    if not skip_semantic and structural["score"] >= STRUCTURAL_PASS_THRESHOLD:
        semantic = await _run_semantic_check(client, sem, model, item)

    # Determine overall verdict
    structural_pass = structural["score"] >= STRUCTURAL_PASS_THRESHOLD
    semantic_pass = semantic.get("verdict", "pass") == "pass"

    verdict = "pass" if (structural_pass and semantic_pass) else "fail"

    return {
        "scenario_id": sid,
        "env_id": item.get("env_id"),
        "conflict_type": item.get("conflict_type"),
        "difficulty": item.get("difficulty"),
        "verdict": verdict,
        "structural": structural,
        "semantic": semantic if semantic else {"skipped": True},
    }


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Step 3: cross-artifact consistency check")
    parser.add_argument("--input_env", type=str,
                        default="../environment_curation/final_result/env_with_code.json")
    parser.add_argument("--input_scenarios", type=str,
                        default="../dynamic_injection/temp_result/step1_scenario_design.json")
    parser.add_argument("--input_configs", type=str,
                        default="../dynamic_injection/temp_result/step2_query_and_config.json")
    parser.add_argument("--input_code", type=str,
                        default="../dynamic_injection/temp_result/step3_conflict_code.json")
    parser.add_argument("--input_evaluation", type=str,
                        default="temp_result/step1_evaluation.json")
    parser.add_argument("--output", type=str, default=TEMP_PATH)
    parser.add_argument("--model", type=str, default="gpt-5.4")
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--skip_semantic", action="store_true",
                        help="Skip LLM semantic check (run structural only)")
    args = parser.parse_args()

    print_step_banner(STEP, model=args.model, skip_semantic=args.skip_semantic)

    # Load all artifact sources
    env_data = load_json(args.input_env)
    env_map = env_data if isinstance(env_data, dict) else {e["env_id"]: e for e in (env_data or [])}

    scenarios = load_existing_items(args.input_scenarios)
    scenario_map = {s["scenario_id"]: s for s in scenarios if "scenario_id" in s}

    configs = load_existing_items(args.input_configs)
    config_map = {c["scenario_id"]: c for c in configs if "scenario_id" in c}

    codes = load_existing_items(args.input_code)
    code_map = {c["scenario_id"]: c for c in codes if "scenario_id" in c}

    evaluations = load_existing_items(args.input_evaluation)
    eval_map = {e["scenario_id"]: e for e in evaluations if "scenario_id" in e}

    # Merge all artifacts per scenario
    work_items = []
    for sid, eval_item in eval_map.items():
        env_id = eval_item.get("env_id", "")
        scenario = scenario_map.get(sid, {})
        config = config_map.get(sid, {})
        code = code_map.get(sid, {})

        merged = {
            "scenario_id": sid,
            "env_id": env_id,
            "conflict_type": eval_item.get("conflict_type"),
            "difficulty": eval_item.get("difficulty"),
            # From step1
            "user_goal": scenario.get("user_goal", ""),
            "normal_flow": scenario.get("normal_flow", []),
            "recovery_path": scenario.get("recovery_path", ""),
            "impossible_rationale": scenario.get("impossible_rationale", ""),
            "conflict_design": scenario.get("conflict_design", {}),
            # From step2
            "user_query": config.get("user_query", ""),
            "init_config": config.get("init_config", {}),
            "concrete_mutations": config.get("concrete_mutations", []),
            # From step3
            "conflict_env_code": code.get("conflict_env_code", ""),
            "trigger_mechanism": code.get("trigger_mechanism", ""),
            "trigger_condition": code.get("trigger_condition", ""),
            "recovery_guard_condition": code.get("recovery_guard_condition", ""),
            # From step5
            "static_checklist": eval_item.get("static_checklist", []),
            "static_check_functions": eval_item.get("static_check_functions", []),
            "conflict_checklist": eval_item.get("conflict_checklist", []),
            "conflict_check_functions": eval_item.get("conflict_check_functions", []),
        }
        work_items.append(merged)

    # Resume
    existing = load_existing_items(args.output)
    completed = build_completed_map(
        existing,
        key_fn=lambda x: x.get("scenario_id", ""),
        is_completed_fn=lambda x: x.get("verdict") in ("pass", "fail"),
    )
    pending = [w for w in work_items if w["scenario_id"] not in completed]
    print(f"[{STEP}] total={len(work_items)} completed={len(completed)} pending={len(pending)}")

    if not pending:
        print(f"[{STEP}] nothing to do")
        _print_summary(list(completed.values()))
        return

    async def _run():
        client = _get_async_client()
        sem = asyncio.Semaphore(args.concurrency)
        results = []

        tasks = [
            asyncio.create_task(
                _process_item(client, sem, args.model, it, args.skip_semantic)
            )
            for it in pending
        ]
        with tqdm(total=len(pending), desc=STEP) as pbar:
            for fut in asyncio.as_completed(tasks):
                r = await fut
                results.append(r)
                completed[r["scenario_id"]] = r
                if len(results) % SAVE_EVERY_N == 0:
                    checkpoint_json(list(completed.values()), args.output)
                pbar.update(1)
        return results

    new_results = asyncio.run(_run())
    for r in new_results:
        completed[r["scenario_id"]] = r

    all_results = [completed[w["scenario_id"]] for w in work_items if w["scenario_id"] in completed]
    checkpoint_json(all_results, args.output)

    _print_summary(all_results)
    print_step_done(STEP, len(all_results), args.output)


def _print_summary(results: List[Dict[str, Any]]) -> None:
    passed = sum(1 for r in results if r.get("verdict") == "pass")
    failed = len(results) - passed
    print(f"[{STEP}] verdict: {passed} pass / {failed} fail out of {len(results)}")

    # Aggregate structural check failures
    failure_counts: Dict[str, int] = {}
    for r in results:
        structural = r.get("structural", {})
        for name, detail in structural.get("checks", {}).items():
            if not detail.get("passed"):
                failure_counts[name] = failure_counts.get(name, 0) + 1

    if failure_counts:
        print(f"[{STEP}] structural failure distribution:")
        for name, count in sorted(failure_counts.items(), key=lambda x: -x[1]):
            print(f"  {name}: {count} failures")

    semantic_failure_counts: Dict[str, int] = {}
    for r in results:
        semantic = r.get("semantic", {})
        if semantic.get("skipped"):
            continue
        for name, detail in semantic.get("checks", {}).items():
            if not detail.get("passed"):
                semantic_failure_counts[name] = semantic_failure_counts.get(name, 0) + 1

    if semantic_failure_counts:
        print(f"[{STEP}] semantic failure distribution:")
        for name, count in sorted(semantic_failure_counts.items(), key=lambda x: -x[1]):
            print(f"  {name}: {count} failures")


if __name__ == "__main__":
    main()
