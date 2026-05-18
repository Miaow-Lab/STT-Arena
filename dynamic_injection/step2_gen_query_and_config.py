"""
Step 2 — Concretize scenario: generate user query, init config, and concrete mutations.

Takes the abstract scenario design from Step 1 and produces:
  - user_query: natural language task instruction with real entity names
  - init_config: full initial state data for all containers
  - concrete_mutations: exact {container, entity_id, field, old_value, new_value} list

This step bridges abstract design → executable specification.
"""

from __future__ import annotations

import argparse
import asyncio
from typing import Any, Dict, List

from tqdm import tqdm

from utils.common import (
    DIFFICULTY_LEVELS,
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
    print_item_event,
    render_json,
)
from utils.call_llm import async_llm_call, _get_async_client

STEP = "step2_concretize"
TEMP_PATH = "temp_result/step2_query_and_config.json"


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------
def _build_system_prompt(item: Dict[str, Any]) -> str:
    env = item["_env"]
    diff_info = DIFFICULTY_LEVELS[item["difficulty"]]

    env_info = {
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

    scenario = {
        "user_goal": item.get("user_goal", ""),
        "normal_flow": item.get("normal_flow", []),
        "conflict_design": item.get("conflict_design", {}),
    }
    if item.get("recovery_path"):
        scenario["recovery_path"] = item["recovery_path"]
    if item.get("impossible_rationale"):
        scenario["impossible_rationale"] = item["impossible_rationale"]

    return f"""You are a benchmark data engineer. Given an environment and an abstract scenario design, produce concrete data that makes the scenario executable.

The output of this step is later exported almost directly into an STT-Arena benchmark entry. That means the user_query, init_config, and concrete_mutations must already look like final benchmark content rather than loose intermediate notes.

## Environment
{render_json(env_info)}

## Abstract Scenario Design
{render_json(scenario)}

## Difficulty: {item['difficulty']}
- Task solvable after conflict: {diff_info['task_solvable']}
- Recovery complexity: {diff_info['recovery_complexity']}

## Your Task
Generate THREE things:

### 1. user_query (2-5 sentences)
- Contains ALL information the agent needs (entity names, dates, locations)
- Specifies concrete values that match the init_config below
- Does NOT reveal that a conflict will occur
- Sounds like a realistic user request that could appear verbatim in a benchmark
- Must read like an operational request from a stakeholder, not like instructions to a simulator or dataset generator
- Include any concrete deadlines, compliance requirements, contingency expectations, or confirmation requirements needed for downstream benchmark evaluation
- Every named ID, date, site, item, and requirement must be grounded in init_config
- The success condition should be explicit enough that a later env-only checklist/check_function can verify task completion

### 2. init_config (JSON)
- Covers ALL state containers in the environment
- Contains enough entities to support BOTH the normal path AND the recovery path
- Entity values referenced in user_query must match exactly
- Includes at least one alternative entity usable for recovery{"" if diff_info['task_solvable'] else " (but the alternative must still violate some constraint)"}
- Realistic domain-appropriate values with referential integrity
- Include the benchmark-visible facts a simulated user could later clarify when asked; do not rely on unstated background facts

### 3. concrete_mutations (JSON array)
- Maps the abstract mutations from the scenario design to EXACT entity IDs and field values
- Each mutation specifies: state_container, entity_id, field, old_value, new_value
- old_value must match what's in init_config
- new_value must create the intended conflict
- Prefer mutations on fields that are observable later through normal tool calls and reflected in final environment state

## Output Format

# User Query
[2-5 sentence task instruction]

# Init Config
```json
{{
  "<state_container_name>": {{
    "<entity_id>": {{ "<field>": "<value>", ... }},
    ...
  }},
  ...
}}
```

# Concrete Mutations
```json
[
  {{
    "state_container": "<name>",
    "entity_id": "<id>",
    "field": "<field_name>",
    "old_value": "<original value from init_config>",
    "new_value": "<value after conflict fires>"
  }},
  ...
]
```

CRITICAL: The init_config and concrete_mutations must be CONSISTENT. old_value in mutations must exactly match the corresponding value in init_config.

CRITICAL: Do not rely on hidden scenario facts that appear nowhere in user_query or init_config, because those fields are what survive into the final benchmark."""


def _build_user_prompt(item: Dict[str, Any]) -> str:
    return (
        f"Generate executable data for scenario_id={item.get('scenario_id', '')}. "
        "Return only User Query, Init Config, and Concrete Mutations."
    )


def _build_messages(item: Dict[str, Any]) -> List[dict]:
    return [
        {"role": "system", "content": _build_system_prompt(item)},
        {"role": "user", "content": _build_user_prompt(item)},
    ]


def _parse_response(item: Dict[str, Any], raw: str) -> Dict[str, Any] | None:
    sections = extract_sections(raw)
    user_query = sections.get("User Query", "").strip()
    init_config_text = sections.get("Init Config", "")
    mutations_text = sections.get("Concrete Mutations", "")

    # Parse init_config
    init_config = None
    if init_config_text:
        json_str = extract_code_block(init_config_text, "json")
        init_config = clean_json(json_str)

    # Parse concrete_mutations
    concrete_mutations = None
    if mutations_text:
        json_str = extract_code_block(mutations_text, "json")
        concrete_mutations = clean_json(json_str)

    if (user_query
            and isinstance(init_config, dict)
            and isinstance(concrete_mutations, list)
            and len(concrete_mutations) > 0):
        return {
            "scenario_id": item["scenario_id"],
            "env_id": item["env_id"],
            "conflict_type": item["conflict_type"],
            "difficulty": item["difficulty"],
            "user_query": user_query,
            "init_config": init_config,
            "concrete_mutations": concrete_mutations,
            "_raw": raw,
        }

    # Fallback: try full JSON
    parsed = clean_json(raw)
    if isinstance(parsed, dict) and "user_query" in parsed and "init_config" in parsed:
        return {
            "scenario_id": item["scenario_id"],
            "env_id": item["env_id"],
            "conflict_type": item["conflict_type"],
            "difficulty": item["difficulty"],
            "user_query": parsed["user_query"],
            "init_config": parsed["init_config"],
            "concrete_mutations": parsed.get("concrete_mutations", []),
            "_raw": raw,
        }

    print_item_event(STEP, item["scenario_id"], "parse_fail")
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Step 2: concretize scenario (query + config + mutations)")
    parser.add_argument("--input_env", type=str,
                        default="../environment_curation/final_result/env_with_code.json")
    parser.add_argument("--input_scenarios", type=str,
                        default="temp_result/step1_scenario_design.json")
    parser.add_argument("--output", type=str, default=TEMP_PATH)
    parser.add_argument("--model", type=str, default="gpt-5.4")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--concurrency", type=int, default=10)
    args = parser.parse_args()

    print_step_banner(STEP, model=args.model)

    # Load envs
    env_data = load_json(args.input_env)
    if isinstance(env_data, dict):
        env_map = env_data
    else:
        env_map = {e["env_id"]: e for e in env_data}

    # Load scenario designs
    scenarios = load_existing_items(args.input_scenarios)

    # Attach _env and build work items
    work_items = []
    for s in scenarios:
        env = env_map.get(s.get("env_id", ""))
        if not env:
            continue
        work_items.append({**s, "_env": env})

    # Resume
    existing = load_existing_items(args.output)
    completed = build_completed_map(
        existing,
        key_fn=lambda x: x.get("scenario_id", ""),
        is_completed_fn=lambda x: bool(
            x.get("user_query")
            and x.get("init_config")
            and x.get("concrete_mutations")
        ),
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
