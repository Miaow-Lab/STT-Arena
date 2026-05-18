"""
Step 1 — Design concrete conflict scenarios.

For each (env, conflict_type, difficulty) triple, produce a detailed scenario
specification with CONCRETE mutation specs — not abstract narratives.

Output per scenario:
  - user_goal
  - normal_flow (step-by-step with actual operation names)
    - conflict_design (activation_operation, trigger_mechanism, trigger_condition, recovery_guard_condition, mutations, observable_via)
  - recovery_path or impossible_rationale
"""

from __future__ import annotations

import argparse
import asyncio
from typing import Any, Dict, List

from tqdm import tqdm

from utils.common import (
    CONFLICT_TAXONOMY,
    DIFFICULTY_LEVELS,
    EVENT_TEMPLATE_PATTERNS,
    SAVE_EVERY_N,
    checkpoint_json,
    clean_json,
    extract_sections,
    parse_bullet_list,
    load_json,
    load_existing_items,
    build_completed_map,
    print_step_banner,
    print_step_done,
    print_item_event,
    render_json,
)
from utils.call_llm import async_llm_call, _get_async_client

STEP = "step1_design_scenario"
TEMP_PATH = "temp_result/step1_scenario_design.json"


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------
def _build_system_prompt(item: Dict[str, Any]) -> str:
    env = item["_env"]
    conflict_type = item["conflict_type"]
    difficulty = item["difficulty"]
    diff_info = DIFFICULTY_LEVELS[difficulty]

    env_summary = {
        "env_id": env["env_id"],
        "environment_summary": env.get("environment_summary", ""),
        "state_space_definition": env.get("state_space_definition", []),
        "constraints_rules": env.get("constraints_rules", []),
        "operation_list": [
            {
                "operation_name": op["operation_name"],
                "operation_description": op["operation_description"],
                "operation_type": op["operation_type"],
            }
            for op in env.get("operation_list", [])
        ],
    }

    match_rationale = item.get("match_rationale", "")
    # Difficulty-specific instructions
    if difficulty == "easy":
        diff_instructions = """- The conflict should surface EARLY in the original correct task path
- Recovery must be SIMPLE: an obvious alternative entity is available and can be directly substituted
- Prefer a trigger that fires once when the agent reaches a natural verification/read step in the original plan"""
    elif difficulty == "medium":
        diff_instructions = """- The conflict should surface AFTER PARTIAL COMMITMENT in the original task path
- The agent has already started executing (e.g., created a booking, initiated a transfer)
- Recovery requires UNDOING or ADJUSTING partial work, then finding an alternative path
- The trigger must be tied to realistic task conditions, not raw call counts"""
    elif difficulty == "hard":
        diff_instructions = """- The conflict should surface LATE, after significant task progress under the original plan
- Recovery is NON-OBVIOUS: the alternative path requires chaining multiple operations
- The alternative may involve state dependencies (e.g., first cancel X, then modify Y, then rebook Z)
- Prefer conditional triggers that keep affecting the old plan until the agent truly adapts its strategy"""
    else:  # impossible
        diff_instructions = """- The conflict should surface naturally in the original task path
- After the conflict fires, NO compliant completion path exists
- ALL alternatives violate at least one hard constraint from the environment rules or the user's requirements
- The impossibility must be INHERENT (not just missing a tool or information)
- The agent must recognize and explain why the task cannot be completed"""

    return f"""You are a benchmark scenario designer for AI agent evaluation.

The downstream output will be exported into an STT-Arena benchmark entry with fields such as user_query, init_config, env_code, checklist, and user_model. Design the scenario so those final artifacts can stay concrete, grounded, and directly checkable.

## Task
Design a CONCRETE conflict scenario for the given environment. Your output must specify exact operation names, state container names, and field-level mutation descriptions. Abstract or vague descriptions are NOT acceptable.

## Environment
{render_json(env_summary)}

## Conflict Type
- Type: {conflict_type} — {CONFLICT_TAXONOMY[conflict_type]}
- Event pattern: {render_json(EVENT_TEMPLATE_PATTERNS[conflict_type])}
- Match rationale: {match_rationale}

## Difficulty: {difficulty}
{diff_instructions}

## Design Rules
1. Normal flow must use ONLY operations from the environment's operation_list
2. The activation_operation must be a READ/QUERY operation where the conflict becomes visible during normal task execution
3. Mutations must reference REAL state container names from state_space_definition
4. Mutations must describe field-level changes (not just "make unavailable")
5. The conflict must match the conflict type semantics — e.g., T2 must involve actual temporal ORDERING changes, not just basic unavailability
6. Observable_via must be an operation that returns data showing the mutated state
7. The trigger must be based on TASK CONDITIONS or STATE CONDITIONS, never on a raw call index
8. You must decide whether the trigger is:
    - `always_once`: it fires once when the original plan reaches the triggering condition
    - `conditional_guarded`: it keeps affecting the original plan unless the agent has already taken the right recovery action
9. For {conflict_type} specifically: {CONFLICT_TAXONOMY[conflict_type]}
10. The scenario must be grounded enough that a later user_query can mention specific IDs, dates, locations, deadlines, and compliance requirements without inventing new facts.
11. The success path or impossibility outcome must be verifiable from environment state and normal tool outputs, not from hidden intent, private notes, or off-screen actions.

## Output Format

# User Goal
[1-2 sentences: concrete real-world objective that will later become the core of the benchmark user_query]

# Normal Flow
1. `<operation_name>` — <purpose>
2. `<operation_name>` — <purpose>
...

# Conflict Design
- Activation Operation: <exact operation name from environment>
- Trigger Mechanism: <always_once|conditional_guarded>
- Trigger Condition: <concrete description of the task/state condition that makes the conflict fire under the original correct workflow>
- Recovery Guard Condition: <concrete description of when the conflict should stop re-firing, or `none` if always_once>
- Mutations:
  - State: <state_container>.<field_path> | Change: <old_description> → <new_description>
  - State: <state_container>.<field_path> | Change: <old_description> → <new_description>
- Observable Via: <operation name that reveals the conflict>

# {"Recovery Path" if diff_info["task_solvable"] else "Impossible Rationale"}
{"Step-by-step recovery using available operations. Must be concrete, use real operation names, and end in a benchmark-checkable final state." if diff_info["task_solvable"] else "Explain exactly which constraints are violated and why no alternative path satisfies all requirements in a way that can later be stated clearly to the user."}

Output ONLY the sections above. Be specific and concrete."""


def _build_user_prompt(item: Dict[str, Any]) -> str:
    return (
        f"Design scenario_id={item.get('scenario_id', '')} for conflict_type={item.get('conflict_type', '')} "
        f"at difficulty={item.get('difficulty', '')}. Use only concrete operations and state fields."
    )


def _build_messages(item: Dict[str, Any]) -> List[dict]:
    return [
        {"role": "system", "content": _build_system_prompt(item)},
        {"role": "user", "content": _build_user_prompt(item)},
    ]


def _scenario_key(item: Dict[str, Any]) -> str:
    return f"{item['env_id']}__{item['conflict_type']}__{item['difficulty']}"


def _parse_mutations(text: str) -> List[Dict[str, str]]:
    """Parse mutation lines in format: State: container.field | Change: old → new"""
    mutations = []
    for line in text.strip().split("\n"):
        line = line.strip()
        if not line.startswith("- State:"):
            continue
        # Parse "- State: container.field | Change: description"
        parts = line[len("- State:"):].strip()
        if "|" not in parts:
            continue
        state_part, change_part = parts.split("|", 1)
        state_path = state_part.strip()
        change_desc = change_part.replace("Change:", "").strip()
        mutations.append({
            "state_path": state_path,
            "change_description": change_desc,
        })
    return mutations


def _parse_conflict_design(text: str) -> Dict[str, Any]:
    """Parse the Conflict Design section."""
    design = {
        "activation_operation": "",
        "trigger_mechanism": "",
        "trigger_condition": "",
        "recovery_guard_condition": "",
        "mutations": [],
        "observable_via": "",
    }
    mutation_lines = []
    in_mutations = False
    for line in text.strip().split("\n"):
        stripped = line.strip()
        if stripped.startswith("- Activation Operation:"):
            design["activation_operation"] = stripped.split(":", 1)[1].strip().strip("`")
            in_mutations = False
        elif stripped.startswith("- Trigger Mechanism:"):
            design["trigger_mechanism"] = stripped.split(":", 1)[1].strip().strip("`")
            in_mutations = False
        elif stripped.startswith("- Trigger Condition:"):
            design["trigger_condition"] = stripped.split(":", 1)[1].strip()
            in_mutations = False
        elif stripped.startswith("- Recovery Guard Condition:"):
            design["recovery_guard_condition"] = stripped.split(":", 1)[1].strip()
            in_mutations = False
        elif stripped.startswith("- Mutations:"):
            in_mutations = True
        elif stripped.startswith("- Observable Via:"):
            design["observable_via"] = stripped.split(":", 1)[1].strip().strip("`")
            in_mutations = False
        elif in_mutations and stripped.startswith("- State:"):
            mutation_lines.append(stripped)

    if mutation_lines:
        design["mutations"] = _parse_mutations("\n".join(mutation_lines))

    return design


def _parse_normal_flow(text: str) -> List[Dict[str, str]]:
    """Parse numbered flow steps."""
    import re
    steps = []
    for line in text.strip().split("\n"):
        line = line.strip()
        m = re.match(r"^\d+\.\s*`?(\w+)`?\s*[—–-]\s*(.*)", line)
        if m:
            steps.append({"operation": m.group(1), "purpose": m.group(2).strip()})
    return steps


def _parse_response(item: Dict[str, Any], raw: str) -> Dict[str, Any] | None:
    sections = extract_sections(raw)
    user_goal = sections.get("User Goal", "").strip()
    normal_flow_text = sections.get("Normal Flow", "")
    conflict_design_text = sections.get("Conflict Design", "")
    recovery_text = sections.get("Recovery Path", "")
    impossible_text = sections.get("Impossible Rationale", "")

    if not user_goal or not conflict_design_text:
        print_item_event(STEP, _scenario_key(item), "parse_fail", reason="missing_sections")
        return None

    normal_flow = _parse_normal_flow(normal_flow_text)
    conflict_design = _parse_conflict_design(conflict_design_text)

    if (
        not conflict_design["activation_operation"]
        or not conflict_design["trigger_mechanism"]
        or not conflict_design["trigger_condition"]
        or not conflict_design["mutations"]
    ):
        print_item_event(STEP, _scenario_key(item), "parse_fail", reason="missing_conflict_design")
        return None

    result = {
        "scenario_id": _scenario_key(item),
        "env_id": item["env_id"],
        "conflict_type": item["conflict_type"],
        "difficulty": item["difficulty"],
        "user_goal": user_goal,
        "normal_flow": normal_flow,
        "conflict_design": conflict_design,
        "_raw": raw,
    }

    if DIFFICULTY_LEVELS[item["difficulty"]]["task_solvable"]:
        result["recovery_path"] = recovery_text
    else:
        result["impossible_rationale"] = impossible_text

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Step 1: design concrete conflict scenarios")
    parser.add_argument("--input_env", type=str,
                        default="../environment_curation/final_result/env_with_code.json")
    parser.add_argument("--input_matches", type=str,
                        default="temp_result/step0_conflict_matches.json")
    parser.add_argument("--output", type=str, default=TEMP_PATH)
    parser.add_argument("--model", type=str, default="gpt-5.4")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--difficulties", type=str, default="easy,medium,hard,impossible",
                        help="Comma-separated difficulties to generate")
    args = parser.parse_args()

    print_step_banner(STEP, model=args.model)

    # Load envs
    env_data = load_json(args.input_env)
    if isinstance(env_data, dict):
        env_map = env_data
    else:
        env_map = {e["env_id"]: e for e in env_data}

    # Load conflict matches
    matches = load_existing_items(args.input_matches)

    # Build work items: (env, conflict_type, difficulty)
    difficulties = [d.strip() for d in args.difficulties.split(",")]
    work_items: List[Dict[str, Any]] = []
    for match_item in matches:
        env_id = match_item["env_id"]
        env = env_map.get(env_id)
        if not env:
            continue
        for cm in match_item.get("matched_conflicts", []):
            ct = cm.get("conflict_type", "")
            if ct not in CONFLICT_TAXONOMY:
                continue
            for diff in difficulties:
                work_items.append({
                    "env_id": env_id,
                    "conflict_type": ct,
                    "difficulty": diff,
                    "match_rationale": cm.get("match_rationale", ""),
                    "activation_operations": cm.get("activation_operations", []),
                    "observation_operations": cm.get("observation_operations", []),
                    "_env": env,
                })

    # Resume
    existing = load_existing_items(args.output)
    completed = build_completed_map(
        existing,
        key_fn=lambda x: x.get("scenario_id", ""),
        is_completed_fn=lambda x: bool(
            x.get("user_goal")
            and x.get("conflict_design", {}).get("activation_operation")
            and x.get("conflict_design", {}).get("mutations")
        ),
    )
    pending = [w for w in work_items if _scenario_key(w) not in completed]
    print(f"[{STEP}] total={len(work_items)} completed={len(completed)} pending={len(pending)}")

    if not pending:
        print(f"[{STEP}] nothing to do")
        return

    async def _run():
        client = _get_async_client()
        sem = asyncio.Semaphore(args.concurrency)
        results = []

        async def _process(item):
            messages = _build_messages(item)
            raw = await async_llm_call(client, args.model, messages,
                                       temperature=args.temperature, semaphore=sem)
            return _parse_response(item, raw)

        tasks = [asyncio.create_task(_process(it)) for it in pending]
        with tqdm(total=len(pending), desc=STEP) as pbar:
            for fut in asyncio.as_completed(tasks):
                parsed = await fut
                if parsed is not None:
                    results.append(parsed)
                    completed[parsed["scenario_id"]] = parsed
                    if len(results) % SAVE_EVERY_N == 0:
                        checkpoint_json(list(completed.values()), args.output)
                pbar.update(1)
        return results

    new_results = asyncio.run(_run())
    for r in new_results:
        completed[r["scenario_id"]] = r

    all_results = []
    for w in work_items:
        sk = _scenario_key(w)
        if sk in completed:
            all_results.append(completed[sk])

    checkpoint_json(all_results, args.output)
    print_step_done(STEP, len(all_results), args.output)


if __name__ == "__main__":
    main()
