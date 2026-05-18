"""
Step 3 — Generate conflict environment code.

Given the original env class code + concrete mutation spec from Step 2,
generate the modified environment class that fires the conflict deterministically.
"""

from __future__ import annotations

import argparse
import asyncio
from typing import Any, Dict, List

from tqdm import tqdm

from utils.common import (
    CONFLICT_TAXONOMY,
    SAVE_EVERY_N,
    checkpoint_json,
    extract_sections,
    extract_code_block,
    load_json,
    load_existing_items,
    build_completed_map,
    print_step_banner,
    print_step_done,
    print_item_event,
)
from utils.call_llm import async_llm_call, _get_async_client

STEP = "step3_gen_conflict_code"
TEMP_PATH = "temp_result/step3_conflict_code.json"


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------
def _build_system_prompt(item: Dict[str, Any]) -> str:
    env = item["_env"]
    conflict_type = item["conflict_type"]

    conflict_design = item.get("conflict_design", {})
    concrete_mutations = item.get("concrete_mutations", [])
    activation_op = conflict_design.get("activation_operation", "")
    trigger_mechanism = conflict_design.get("trigger_mechanism", "always_once")
    trigger_condition = conflict_design.get("trigger_condition", "")
    recovery_guard_condition = conflict_design.get("recovery_guard_condition", "none")
    observable_op = conflict_design.get("observable_via", "")

    # Build a human-readable mutation instruction
    mutation_instructions = []
    for i, m in enumerate(concrete_mutations, 1):
        container = m.get("state_container", "")
        entity = m.get("entity_id", "")
        field = m.get("field", "")
        old_val = m.get("old_value", "")
        new_val = m.get("new_value", "")
        mutation_instructions.append(
            f"  {i}. self.{container}['{entity}']['{field}'] = {repr(new_val)}  "
            f"# was {repr(old_val)}"
        )
    mutation_block = "\n".join(mutation_instructions) if mutation_instructions else "  # (no mutations specified)"

    return f"""You are an expert Python developer. Modify an environment class to inject a deterministic conflict trigger.

The resulting class will be exported verbatim as the benchmark env_code, so it must remain self-contained, realistic, and faithful to the environment's public API.

## Original Environment Code
```python
{env.get("env_class_code", "")}
```

## Conflict Specification
- Type: {conflict_type} — {CONFLICT_TAXONOMY[conflict_type]}
- Activation Operation: `{activation_op}` (the method that triggers the conflict)
- Trigger Mechanism: `{trigger_mechanism}`
- Trigger Condition: {trigger_condition}
- Recovery Guard Condition: {recovery_guard_condition}
- Observable Via: `{observable_op}`

## Exact Mutations to Apply
When the trigger condition is met inside `{activation_op}`, apply these EXACT changes:
{mutation_block}

## Injection Rules
1. Add `self._conflict_triggered = False` to `__init__`
2. The trigger must be driven by REAL task/state conditions, NEVER by raw call counts
3. Implement the trigger inside `{activation_op}` using the current method arguments and/or current environment state
4. If the mechanism is `always_once`:
    - fire once when the trigger condition is first met in the original task path
    - apply the EXACT mutations listed above
    - set `self._conflict_triggered = True`
5. If the mechanism is `conditional_guarded`:
    - fire whenever the trigger condition is met and the recovery guard condition is NOT satisfied
    - use `self._conflict_triggered` only as bookkeeping, not as a raw-call proxy
    - once the recovery guard condition is satisfied, the old-plan trigger should no longer keep firing
6. The method must still return its NORMAL result (not an error) even when triggering
7. After triggering, all methods must work with the MUTATED state naturally
8. Do NOT add artificial error returns or special-case handling — the conflict is discovered through normal data queries
9. The `{observable_op}` method needs NO special changes unless the original code truly requires it
10. Preserve method names, argument signatures, and normal return schemas so the exported benchmark tools remain compatible
11. Do not expose internal trigger bookkeeping in user-visible return payloads
12. Do not add meta comments or text referring to benchmark generation, prompts, or synthetic data
13. Output the COMPLETE class. Not a diff or partial snippet.

## Output Format

# Conflict Environment Code
```python
<complete modified Python class>
```

Output ONLY the section above."""


def _build_user_prompt(item: Dict[str, Any]) -> str:
    return (
        f"Rewrite the environment class for scenario_id={item.get('scenario_id', '')} and return only the complete "
        "Conflict Environment Code section."
    )


def _build_messages(item: Dict[str, Any]) -> List[dict]:
    return [
        {"role": "system", "content": _build_system_prompt(item)},
        {"role": "user", "content": _build_user_prompt(item)},
    ]


def _parse_response(item: Dict[str, Any], raw: str) -> Dict[str, Any] | None:
    sections = extract_sections(raw)

    code_section = sections.get("Conflict Environment Code", "")
    conflict_env_code = extract_code_block(code_section, "python") if code_section else ""

    if conflict_env_code and "class " in conflict_env_code and "_conflict_triggered" in conflict_env_code:
        return {
            "scenario_id": item["scenario_id"],
            "env_id": item["env_id"],
            "conflict_type": item["conflict_type"],
            "difficulty": item["difficulty"],
            "original_env_code": item["_env"].get("env_class_code", ""),
            "conflict_env_code": conflict_env_code,
            "activation_method": item.get("conflict_design", {}).get("activation_operation", ""),
            "trigger_mechanism": item.get("conflict_design", {}).get("trigger_mechanism", ""),
            "trigger_condition": item.get("conflict_design", {}).get("trigger_condition", ""),
            "recovery_guard_condition": item.get("conflict_design", {}).get("recovery_guard_condition", ""),
            "concrete_mutations": item.get("concrete_mutations", []),
            "_raw": raw,
        }

    print_item_event(STEP, item["scenario_id"], "parse_fail")
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Step 3: generate conflict environment code")
    parser.add_argument("--input_env", type=str,
                        default="../environment_curation/final_result/env_with_code.json")
    parser.add_argument("--input_scenarios", type=str,
                        default="temp_result/step1_scenario_design.json")
    parser.add_argument("--input_configs", type=str,
                        default="temp_result/step2_query_and_config.json")
    parser.add_argument("--output", type=str, default=TEMP_PATH)
    parser.add_argument("--model", type=str, default="gpt-5.4-mini")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--concurrency", type=int, default=20)
    args = parser.parse_args()

    print_step_banner(STEP, model=args.model)

    # Load envs
    env_data = load_json(args.input_env)
    if isinstance(env_data, dict):
        env_map = env_data
    else:
        env_map = {e["env_id"]: e for e in env_data}

    # Load scenario designs (step1) and configs (step2)
    scenarios = load_existing_items(args.input_scenarios)
    scenario_map = {s["scenario_id"]: s for s in scenarios if "scenario_id" in s}

    configs = load_existing_items(args.input_configs)
    config_map = {c["scenario_id"]: c for c in configs if "scenario_id" in c}

    # Build work items
    work_items = []
    for sid, cfg in config_map.items():
        scenario = scenario_map.get(sid)
        env = env_map.get(cfg.get("env_id", ""))
        if not scenario or not env:
            continue
        item = {
            **scenario,
            "init_config": cfg.get("init_config", {}),
            "concrete_mutations": cfg.get("concrete_mutations", []),
            "user_query": cfg.get("user_query", ""),
            "_env": env,
        }
        work_items.append(item)

    # Resume
    existing = load_existing_items(args.output)
    completed = build_completed_map(
        existing,
        key_fn=lambda x: x.get("scenario_id", ""),
        is_completed_fn=lambda x: bool(x.get("conflict_env_code")),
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

    all_results = [completed[w["scenario_id"]] for w in work_items if w["scenario_id"] in completed]
    checkpoint_json(all_results, args.output)
    print_step_done(STEP, len(all_results), args.output)


if __name__ == "__main__":
    main()
