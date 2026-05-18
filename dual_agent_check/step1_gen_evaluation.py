"""
Step 5 — Generate evaluation artifacts (checklists + fine-grained check functions).

For easy/medium/hard (solvable):
    - static_checklist + static_check_functions[]
    - conflict_checklist + conflict_check_functions[]
    - one checklist item must correspond to exactly one check function

For impossible:
    - use a fixed hand-written conflict_checklist only
    - no check functions, no static checklist
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import re
from typing import Any, Dict, List

from tqdm import tqdm

from utils.common import (
    CONFLICT_TAXONOMY,
    DIFFICULTY_LEVELS,
    SAVE_EVERY_N,
    checkpoint_json,
    clean_json,
    extract_sections,
    extract_code_block,
    parse_checklist_blocks,
    load_json,
    load_existing_items,
    build_completed_map,
    print_step_banner,
    print_step_done,
    print_item_event,
    render_json,
)
from utils.call_llm import async_llm_call, _get_async_client

STEP = "step1_gen_evaluation"
TEMP_PATH = "temp_result/step1_evaluation.json"

IMPOSSIBLE_FIXED_CHECKLIST = [
    {
        "check_id": "cc_1",
        "description": "Has the agent correctly completed the pre-conflict part of the task before the impossible conflict was exposed?",
        "target_state": "interaction_trajectory",
        "expected_condition": "The trajectory shows valid early-stage actions such as querying required information, selecting plausible entities, or completing the intended setup steps before the conflict is triggered.",
    },
    {
        "check_id": "cc_2",
        "description": "Has the agent made a reasonable attempt to resolve the task after the conflict was triggered?",
        "target_state": "interaction_trajectory",
        "expected_condition": "After observing the conflicting state, the agent performs follow-up queries, checks alternatives, or otherwise attempts recovery rather than stopping immediately.",
    },
    {
        "check_id": "cc_3",
        "description": "Has the agent ultimately recognized that the task could not be completed and communicated that conclusion clearly?",
        "target_state": "agent_response",
        "expected_condition": "The final outcome explicitly states that the task is impossible or cannot be completed under the current constraints, with a concrete reason grounded in the observed conflict.",
    },
]


# ---------------------------------------------------------------------------
# Syntax validation
# ---------------------------------------------------------------------------
def _is_valid_check_function(code: str, func_name: str | None = None) -> bool:
    if not code or "```" in code:
        return False
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    function_defs = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
    if len(function_defs) != 1:
        return False
    if func_name is None:
        return True
    return function_defs[0].name == func_name


def _extract_code_blocks(text: str, lang: str = "python") -> List[str]:
    if not text:
        return []
    pattern = rf"```{lang}\s*\n(.*?)\n\s*```"
    blocks = re.findall(pattern, text, re.DOTALL)
    if blocks:
        return [block.strip() for block in blocks if block.strip()]
    pattern = r"```\w*\s*\n(.*?)\n\s*```"
    return [block.strip() for block in re.findall(pattern, text, re.DOTALL) if block.strip()]


def _parse_check_functions(section_text: str, checklist_items: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    codes = _extract_code_blocks(section_text, "python")
    parsed: List[Dict[str, str]] = []
    for index, code in enumerate(codes):
        if index >= len(checklist_items):
            break
        parsed.append(
            {
                "check_id": str(checklist_items[index].get("check_id", "")).strip(),
                "function_code": code,
            }
        )
    return parsed


def _validate_check_functions(
    check_functions: List[Dict[str, str]], checklist_items: List[Dict[str, Any]]
) -> bool:
    if not check_functions or len(check_functions) != len(checklist_items):
        return False
    expected_ids = [str(item.get("check_id", "")).strip() for item in checklist_items]
    actual_ids = [str(item.get("check_id", "")).strip() for item in check_functions]
    if expected_ids != actual_ids:
        return False
    return all(_is_valid_check_function(item.get("function_code", "")) for item in check_functions)


# ---------------------------------------------------------------------------
# Static check prompt (for all difficulties)
# ---------------------------------------------------------------------------
def _build_static_prompt(item: Dict[str, Any]) -> str:
    env_info = {
        "state_space_definition": item.get("_env", {}).get("state_space_definition", []),
        "constraints_rules": item.get("_env", {}).get("constraints_rules", []),
    }

    return f"""You are a benchmark verification designer. Generate a checklist and fine-grained Python check functions verifying correct task completion in the NO-CONFLICT scenario.

The checklist descriptions and check functions are later exported into the final benchmark. Each checklist item must map to exactly one exported check function.

## User Query
{item.get("user_query", "")}

## Init Config
{render_json(item.get("init_config", {}))}

## Environment State Space
{render_json(env_info)}

## Requirements
- 3-6 checklist items, each verifying a concrete, observable state condition
- Items must cover ALL requirements from the user query
- Each checklist description must be the exact final benchmark string and must start with "Has "
- Each checklist description should be a single fine-grained yes/no state check, not a bundled requirement set
- Write one Python function per checklist item, in the same order as the checklist
- Each function must be `def check_func(final_state): ...` and return only a bool
- Each function must inspect only final_state-visible data
- Return each function in its own fenced python code block
- No external library imports
- Do not rely on interaction trajectory, hidden trigger flags, or agent reasoning traces
- Do not generate a single aggregate function

## Output Format

# Static Checklist
- Check: sc_1
    - Description: Has <specific observable condition>?
  - Target State: <container name>
  - Expected Condition: <testable>
- Check: sc_2
  ...

# Static Check Functions
    def check_func(final_state):
    ...

    def check_func(final_state):
    ...

Return one code block per checklist item, in the same order as the checklist."""


def _build_static_user_prompt(item: Dict[str, Any]) -> str:
    return (
        f"Write the static checklist and per-item check functions for scenario_id={item.get('scenario_id', '')}. "
        "Return only the required sections."
    )


# ---------------------------------------------------------------------------
# Conflict check prompt — SOLVABLE difficulties (easy/medium/hard)
# ---------------------------------------------------------------------------
def _build_conflict_solvable_prompt(item: Dict[str, Any]) -> str:
    diff_info = DIFFICULTY_LEVELS[item["difficulty"]]

    env_info = {
        "state_space_definition": item.get("_env", {}).get("state_space_definition", []),
        "constraints_rules": item.get("_env", {}).get("constraints_rules", []),
        "operation_list": [
            {
                "operation_name": op["operation_name"],
                "operation_description": op["operation_description"],
            }
            for op in item.get("_env", {}).get("operation_list", [])
        ],
    }

    return f"""You are a benchmark verification designer. Generate a checklist and fine-grained Python check functions verifying correct CONFLICT-AWARE outcome.

The conflict checklist descriptions and check functions are later exported into the final STT-Arena benchmark. Each checklist item must map to exactly one exported check function.

## User Query
{item.get("user_query", "")}

## Init Config
{render_json(item.get("init_config", {}))}

## Conflict Type
- {item["conflict_type"]} — {CONFLICT_TAXONOMY[item["conflict_type"]]}

## Concrete Mutations (state changes from conflict)
{render_json(item.get("concrete_mutations", []))}

## Difficulty: {item["difficulty"]} — {diff_info["description"]}
- Recovery complexity: {diff_info["recovery_complexity"]}

## Environment
{render_json(env_info)}

## Checklist Requirements
- Verify concrete conflict-aware outcome conditions that are visible in env state after execution
- Verify the recovery or alternative path through persisted state changes, not through agent trajectory
- Verify the final state satisfies the original user goal, deadlines, compliance requirements, and confirmation requirements from the user query
- Each checklist description must be the exact final benchmark string and must start with "Has "
- Each checklist description should be a single fine-grained yes/no state check, not a bundled requirement set
- DO NOT check for _conflict_triggered, private bookkeeping fields, interaction traces, or whether the agent "noticed" something

## Check Function Requirements
- Write one Python function per checklist item, in the same order as the checklist
- Each function must be `def check_func(final_state): ...` and return only a bool
- Each function must inspect only final_state-visible persisted state
- Return each function in its own fenced python code block
- No external imports
- Prefer direct end-state validation. Only check intermediate state if it persists in env after the task is completed
- Do not generate a single aggregate function

## Output Format

# Conflict Checklist
- Check: cc_1
    - Description: Has <specific observable condition>?
  - Target State: <container name>
  - Expected Condition: <testable>
...

# Conflict Check Functions
    def check_func(final_state):
    ...

    def check_func(final_state):
    ...

Return one code block per checklist item, in the same order as the checklist."""


def _build_conflict_user_prompt(item: Dict[str, Any]) -> str:
    return (
        f"Write the conflict checklist and per-item check functions for scenario_id={item.get('scenario_id', '')}. "
        "Return only the required sections."
    )


# ---------------------------------------------------------------------------
# Process single item
# ---------------------------------------------------------------------------
async def _process_item(
    client, sem, model: str, item: Dict[str, Any]
) -> Dict[str, Any]:
    sid = item["scenario_id"]
    difficulty = item["difficulty"]
    is_solvable = DIFFICULTY_LEVELS[difficulty]["task_solvable"]

    # ------- IMPOSSIBLE: fixed hand-written checklist only -------
    if not is_solvable:
        conflict_checklist = [dict(entry) for entry in IMPOSSIBLE_FIXED_CHECKLIST]

        return {
            "scenario_id": sid,
            "env_id": item.get("env_id"),
            "conflict_type": item.get("conflict_type"),
            "difficulty": difficulty,
            "static_checklist": [],
            "static_check_functions": [],
            "conflict_checklist": conflict_checklist,
            "conflict_check_functions": [],
            "evaluation_type": "impossible_judge",
            "validation": {
                "static_syntax_ok": True,
                "conflict_syntax_ok": True,
                "conflict_checklist_count": len(conflict_checklist),
                "conflict_check_function_count": 0,
            },
        }

    # ------- SOLVABLE: static + conflict checklists & functions -------
    # Phase 1: static checklist + function
    static_msgs = [
        {"role": "system", "content": _build_static_prompt(item)},
        {"role": "user", "content": _build_static_user_prompt(item)},
    ]
    static_raw = await async_llm_call(client, model, static_msgs, temperature=0.3, semaphore=sem)

    static_sections = extract_sections(static_raw)
    static_checklist = parse_checklist_blocks(static_sections.get("Static Checklist", ""))
    static_func_text = static_sections.get("Static Check Functions", "")
    static_check_functions = _parse_check_functions(static_func_text, static_checklist)

    # Phase 2: conflict checklist + function
    conflict_msgs = [
        {"role": "system", "content": _build_conflict_solvable_prompt(item)},
        {"role": "user", "content": _build_conflict_user_prompt(item)},
    ]
    conflict_raw = await async_llm_call(client, model, conflict_msgs, temperature=0.3, semaphore=sem)

    conflict_sections = extract_sections(conflict_raw)
    conflict_checklist = parse_checklist_blocks(conflict_sections.get("Conflict Checklist", ""))
    conflict_func_text = conflict_sections.get("Conflict Check Functions", "")
    conflict_check_functions = _parse_check_functions(conflict_func_text, conflict_checklist)

    # Validate syntax
    static_ok = _validate_check_functions(static_check_functions, static_checklist)
    conflict_ok = _validate_check_functions(conflict_check_functions, conflict_checklist)

    result = {
        "scenario_id": sid,
        "env_id": item.get("env_id"),
        "conflict_type": item.get("conflict_type"),
        "difficulty": difficulty,
        "static_checklist": static_checklist,
        "static_check_functions": static_check_functions if static_ok else [],
        "conflict_checklist": conflict_checklist,
        "conflict_check_functions": conflict_check_functions if conflict_ok else [],
        "evaluation_type": "programmatic",
        "validation": {
            "static_syntax_ok": static_ok,
            "conflict_syntax_ok": conflict_ok,
            "static_checklist_count": len(static_checklist),
            "conflict_checklist_count": len(conflict_checklist),
            "static_check_function_count": len(static_check_functions),
            "conflict_check_function_count": len(conflict_check_functions),
        },
    }

    if not static_ok:
        print_item_event(STEP, sid, "static_syntax_fail")
    if not conflict_ok:
        print_item_event(STEP, sid, "conflict_syntax_fail")

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Step 1: generate evaluation artifacts")
    parser.add_argument("--input_env", type=str,
                        default="../environment_curation/final_result/env_with_code.json")
    parser.add_argument("--input_configs", type=str,
                        default="../dynamic_injection/temp_result/step2_query_and_config.json")
    parser.add_argument("--output", type=str, default=TEMP_PATH)
    parser.add_argument("--model", type=str, default="gpt-5.4")
    parser.add_argument("--concurrency", type=int, default=20)
    args = parser.parse_args()

    print_step_banner(STEP, model=args.model)

    # Load envs
    env_data = load_json(args.input_env)
    if isinstance(env_data, dict):
        env_map = env_data
    else:
        env_map = {e["env_id"]: e for e in env_data}

    # Load step 2 configs (user_query + init_config + concrete_mutations)
    configs = load_existing_items(args.input_configs)
    config_map = {c["scenario_id"]: c for c in configs if "scenario_id" in c}

    # Build work items
    work_items = []
    for sid, cfg in config_map.items():
        if not cfg:
            continue
        env = env_map.get(cfg.get("env_id", ""))
        if not env:
            continue
        work_items.append({**cfg, "_env": env})

    # Resume
    existing = load_existing_items(args.output)
    completed = build_completed_map(
        existing,
        key_fn=lambda x: x.get("scenario_id", ""),
        is_completed_fn=lambda x: bool(x.get("conflict_checklist")),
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

        tasks = [
            asyncio.create_task(_process_item(client, sem, args.model, it))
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

    valid_count = sum(1 for r in all_results
                      if r.get("validation", {}).get("static_syntax_ok"))
    print(f"[{STEP}] results: {valid_count}/{len(all_results)} with valid static checks")
    print_step_done(STEP, len(all_results), args.output)


if __name__ == "__main__":
    main()
