"""
Step 0 — Match conflict types to environments.

For each environment, ask the LLM which conflict types (from the 9-type taxonomy)
are feasible given the environment's state space, operations, and constraints.
Output: a list of (env_id, conflict_type, match_rationale) triples.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List

from tqdm import tqdm

from utils.common import (
    CONFLICT_TAXONOMY,
    EVENT_TEMPLATE_PATTERNS,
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

STEP = "step0_match_conflicts"
TEMP_PATH = "temp_result/step0_conflict_matches.json"


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------
def _build_system_prompt(env: Dict[str, Any]) -> str:
    taxonomy_block = render_json(
        {k: {"description": v, "event_pattern": EVENT_TEMPLATE_PATTERNS[k]}
         for k, v in CONFLICT_TAXONOMY.items()}
    )

    env_summary = {
        "environment_summary": env.get("environment_summary", ""),
        "state_space_definition": env.get("state_space_definition", []),
        "constraints_rules": env.get("constraints_rules", []),
        "operation_list": env.get("operation_list", []),
    }

    return f"""You are a benchmark designer for spatiotemporal AI agent evaluation.

## Task
Identify which conflict types from the taxonomy are feasible for the given environment.
A conflict type is feasible when the environment's state space and operations can naturally support its activation trigger, fire trigger, and state update.

## Conflict Taxonomy
{taxonomy_block}

## Environment
{render_json(env_summary)}

## Output Format

# Analysis
[Reasoning: which types fit and why, which don't]

# Matched Conflicts
- Conflict: <T1|T2|T3|S1|S2|S3|ST1|ST2|ST3>
  - Rationale: <1-2 sentences>
    - Activation Operations: <comma-separated operation names>
    - Observation Operations: <comma-separated operation names>
- Conflict: <type>
  - Rationale: <explanation>
...

Rules:
- Activation operations are the methods most suitable for making the conflict fire.
- Observation operations are the methods that should reveal the changed state after the conflict fires.
- Use only real operation names from the environment.
- Prefer conflict types whose semantics are truly supported by the available state + operations.

Include only genuinely feasible types (aim for 3–6). Output nothing outside the format above."""


def _build_user_prompt(env: Dict[str, Any]) -> str:
    return (
        f"Review env_id={env.get('env_id', '')} and return only the feasible conflict matches "
        "in the requested markdown format."
    )


def _build_messages(env: Dict[str, Any]) -> List[dict]:
    return [
        {"role": "system", "content": _build_system_prompt(env)},
        {"role": "user", "content": _build_user_prompt(env)},
    ]


def _parse_response(env: Dict[str, Any], raw: str) -> Dict[str, Any] | None:
    sections = extract_sections(raw)
    conflicts_text = sections.get("Matched Conflicts", "")
    if "- Conflict: " not in conflicts_text:
        # Fallback: try JSON parsing for robustness
        matches = clean_json(raw)
        if isinstance(matches, list) and all(isinstance(m, dict) and m.get("conflict_type") for m in matches):
            return {"env_id": env["env_id"], "matched_conflicts": matches, "_raw": raw}
        print_item_event(STEP, env["env_id"], "parse_fail")
        return None

    blocks = conflicts_text.split("- Conflict: ")[1:]
    matches = []
    for block in blocks:
        lines = [l.strip() for l in block.split("\n") if l.strip()]
        if not lines:
            continue
        conflict_type = lines[0].strip()
        rationale = ""
        activation_operations: List[str] = []
        observation_operations: List[str] = []
        for line in lines[1:]:
            if line.startswith("- Rationale: "):
                rationale = line[len("- Rationale: "):].strip()
            elif line.startswith("- Activation Operations: "):
                activation_operations = [x.strip() for x in line[len("- Activation Operations: "):].split(",") if x.strip()]
            elif line.startswith("- Observation Operations: "):
                observation_operations = [x.strip() for x in line[len("- Observation Operations: "):].split(",") if x.strip()]
        matches.append({
            "conflict_type": conflict_type,
            "match_rationale": rationale,
            "activation_operations": activation_operations,
            "observation_operations": observation_operations,
        })

    if not matches:
        print_item_event(STEP, env["env_id"], "parse_fail")
        return None
    return {"env_id": env["env_id"], "matched_conflicts": matches, "_raw": raw}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Step 0: match conflict types to environments")
    parser.add_argument("--input", type=str,
                        default="../environment_curation/final_result/env_with_code.json")
    parser.add_argument("--output", type=str, default=TEMP_PATH)
    parser.add_argument("--model", type=str, default="gpt-5.4")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--concurrency", type=int, default=10)
    args = parser.parse_args()

    print_step_banner(STEP, model=args.model)
    
    # Load environments
    env_data = load_json(args.input)
    if isinstance(env_data, dict):
        envs = list(env_data.values())
    else:
        envs = env_data

    # Load existing results for resume
    existing = load_existing_items(args.output)
    completed = build_completed_map(
        existing,
        key_fn=lambda x: x.get("env_id", ""),
        is_completed_fn=lambda x: bool(x.get("matched_conflicts")) and all(
            isinstance(m, dict)
            and m.get("conflict_type")
            and m.get("match_rationale")
            and m.get("activation_operations")
            and m.get("observation_operations")
            for m in x.get("matched_conflicts", [])
        ),
    )
    print(f"[{STEP}] total={len(envs)} completed={len(completed)} pending={len(envs)-len(completed)}")

    pending = [e for e in envs if e.get("env_id", "") not in completed]

    if not pending:
        print(f"[{STEP}] nothing to do")
        return
    
    # Run async batch
    async def _run():
        client = _get_async_client()
        sem = asyncio.Semaphore(args.concurrency)
        results = []

        async def _process(item):
            messages = _build_messages(item)
            raw = await async_llm_call(client, args.model, messages,
                                       temperature=args.temperature, semaphore=sem)
            return _parse_response(item, raw)

        tasks = [asyncio.create_task(_process(e)) for e in pending]
        with tqdm(total=len(pending), desc=STEP) as pbar:
            for fut in asyncio.as_completed(tasks):
                parsed = await fut
                if parsed is not None:
                    results.append(parsed)
                    completed[parsed["env_id"]] = parsed
                    if len(results) % SAVE_EVERY_N == 0:
                        checkpoint_json(list(completed.values()), args.output)
                pbar.update(1)
        return results

    new_results = asyncio.run(_run())

    # Merge
    for r in new_results:
        completed[r["env_id"]] = r

    all_results = []
    for e in envs:
        eid = e.get("env_id", "")
        if eid in completed:
            all_results.append(completed[eid])

    checkpoint_json(all_results, args.output)
    print_step_done(STEP, len(all_results), args.output)


if __name__ == "__main__":
    main()
