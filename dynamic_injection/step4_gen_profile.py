"""Step 4 -- Generate user profiles for later benchmark export."""

from __future__ import annotations

import argparse
import asyncio
from typing import Any, Dict, List

from tqdm import tqdm

from utils.common import (
    DIFFICULTY_LEVELS,
    SAVE_EVERY_N,
    build_completed_map,
    checkpoint_json,
    clean_json,
    extract_sections,
    load_existing_items,
    load_json,
    parse_bullet_list,
    print_step_banner,
    print_step_done,
)
from utils.call_llm import _get_async_client, async_llm_call

STEP = "step4_gen_profile"
TEMP_PATH = "temp_result/step4_user_profiles.json"


# ---------------------------------------------------------------------------
# User profile generation prompt
# ---------------------------------------------------------------------------
def _build_profile_prompt(item: Dict[str, Any]) -> str:
    diff_info = DIFFICULTY_LEVELS[item["difficulty"]]

    return f"""You are a user persona designer for an AI agent evaluation benchmark.

The profile from this step is later exported into the benchmark user_model configuration. Write the profile so it directly matches the final simulator-facing fields used in the benchmark JSON.

## Context
An AI agent will interact with a simulated user to complete a task in a dynamic environment.

## User Query
{item.get("user_query", "")}

## Scenario
- Environment: {item.get("environment_summary", "")}
- Difficulty: {item["difficulty"]} | Task solvable: {diff_info["task_solvable"]}

## User Profile Requirements
The profile helps the simulator:
1. Respond naturally to agent questions
2. Provide clarification when asked
3. NOT proactively reveal conflict information
4. Express preferences guiding the agent toward or away from solutions
5. {"Accept reasonable alternatives if the original plan fails" if diff_info["task_solvable"] else "Insist on the original requirements; alternatives are NOT acceptable (task is impossible)"}
6. Stay grounded in facts that could plausibly come from the benchmark user_query or init_config-visible world state

## Field Guidance
- Task Goal: summarize the request in one concrete sentence
- Persona: one first-person sentence describing who the user is and why they care
- Context: 1-2 sentences of operational background grounded in the scenario
- Tone: one sentence describing how the simulated user should speak, not just a label
- Known Facts: facts the user can state naturally without being asked
- Withhold Until Asked: facts the user knows but should not volunteer unless the agent asks
- Fidelity Rules: hard rules preventing invention or drift from benchmark facts
- Helpfulness Rules: how the user should answer clarification questions
- Fallback / Decline Cancel Response: short realistic user utterances, not policy text
- Do not invent hidden entities, IDs, deadlines, or domain rules not already supported by the scenario

## Output Format

# User Profile
- Task Goal: <one-sentence task summary>
- Persona: <one first-person sentence>
- Context: <1-2 sentences>
- Tone: <one sentence describing how the user speaks>
- Fallback Response: <short reply when the question is unclear>
- Decline Cancel Response: <short reply encouraging compliant continuation>
- Frustration Threshold: <low|medium|high>
- Flexibility: <{"medium or high" if diff_info["task_solvable"] else "low"}>

# Known Facts
- <fact the user can state without being asked>
...

# Withhold Until Asked
- <fact the user knows but should not volunteer>

# Fidelity Rules
- <rule>

# Helpfulness Rules
- <rule>

# Clarification Responses
- Question: <likely agent question>
    Response: <how user would respond>
..."""


def _build_user_prompt(item: Dict[str, Any]) -> str:
    return (
        f"Create a realistic user profile for scenario_id={item.get('scenario_id', '')} and return only the "
        "requested markdown sections."
    )


def _build_messages(item: Dict[str, Any]) -> List[dict]:
    return [
        {"role": "system", "content": _build_profile_prompt(item)},
        {"role": "user", "content": _build_user_prompt(item)},
    ]


def _parse_profile(item: Dict[str, Any], raw: str) -> Dict[str, Any] | None:
    sections = extract_sections(raw)
    profile_text = sections.get("User Profile", "")

    if not profile_text:
        parsed = clean_json(raw)
        if isinstance(parsed, dict) and (
            "persona_name" in parsed
            or "task_goal" in parsed
            or "known_facts" in parsed
        ):
            return {"scenario_id": item["scenario_id"], "user_profile": parsed}
        return None

    profile = {}
    for line in profile_text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("- ") and ": " in stripped:
            key, _, value = stripped[2:].partition(": ")
            key = key.strip().lower().replace(" ", "_")
            profile[key] = value.strip()

    user_profile = {
        "task_goal": profile.get("task_goal", ""),
        "persona": profile.get("persona", ""),
        "context": profile.get("context", ""),
        "tone": profile.get("tone", ""),
        "fallback_response": profile.get("fallback_response", ""),
        "decline_cancel_response": profile.get("decline_cancel_response", ""),
        "frustration_threshold": profile.get("frustration_threshold", ""),
        "flexibility": profile.get("flexibility", ""),
        "known_facts": parse_bullet_list(sections.get("Known Facts", "")),
        "withhold_until_asked": parse_bullet_list(sections.get("Withhold Until Asked", "")),
        "fidelity_rules": parse_bullet_list(sections.get("Fidelity Rules", "")),
        "helpfulness_rules": parse_bullet_list(sections.get("Helpfulness Rules", "")),
        # Backward-compatible fields for old exporters or cached consumers.
        "persona_name": profile.get("persona", ""),
        "persona_background": profile.get("context", ""),
        "communication_style": profile.get("tone", ""),
        "key_preferences": parse_bullet_list(sections.get("Known Facts", "")),
    }

    # Parse clarification responses
    clarification_text = sections.get("Clarification Responses", "")
    clarifications = {}
    current_topic = None
    for line in clarification_text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("- Question: "):
            current_topic = stripped[len("- Question: "):].strip()
        elif stripped.startswith("- Topic: "):
            current_topic = stripped[len("- Topic: "):].strip()
        elif stripped.startswith("Response: ") and current_topic:
            clarifications[current_topic] = stripped[len("Response: "):].strip()
            current_topic = None
    user_profile["clarification_responses"] = clarifications

    if not (user_profile["persona"] or user_profile["task_goal"]):
        return None

    return {"scenario_id": item["scenario_id"], "user_profile": user_profile}


def main():
    parser = argparse.ArgumentParser(description="Step 4: generate user profiles")
    parser.add_argument("--input_env", type=str,
                        default="../environment_curation/final_result/env_with_code.json")
    parser.add_argument("--input_scenarios", type=str,
                        default="temp_result/step1_scenario_design.json")
    parser.add_argument("--input_configs", type=str,
                        default="temp_result/step2_query_and_config.json")
    parser.add_argument("--output", type=str, default=TEMP_PATH)
    parser.add_argument("--model", type=str, default="gpt-5.4")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--concurrency", type=int, default=10)
    args = parser.parse_args()

    print_step_banner(STEP, model=args.model)

    # Load all data
    env_data = load_json(args.input_env)
    if isinstance(env_data, dict):
        env_map = env_data
    else:
        env_map = {e["env_id"]: e for e in env_data}

    scenarios = load_existing_items(args.input_scenarios)
    scenario_map = {item["scenario_id"]: item for item in scenarios if "scenario_id" in item}
    configs = load_existing_items(args.input_configs)
    profile_candidates = []
    for cfg in configs:
        sid = cfg.get("scenario_id", "")
        env = env_map.get(cfg.get("env_id", ""), {})
        scenario = scenario_map.get(sid, {})
        if not sid or not env or not scenario:
            continue
        profile_candidates.append({
            "scenario_id": sid,
            "difficulty": cfg.get("difficulty", scenario.get("difficulty", "")),
            "user_query": cfg.get("user_query", ""),
            "environment_summary": env.get("environment_summary", ""),
        })

    # Resume profiles
    existing_profiles = load_existing_items(args.output)
    profile_completed = build_completed_map(
        existing_profiles,
        key_fn=lambda x: x.get("scenario_id", ""),
        is_completed_fn=lambda x: bool(x.get("user_profile")),
    )
    pending_profiles = [p for p in profile_candidates if p["scenario_id"] not in profile_completed]
    print(f"[{STEP}] profiles: total={len(profile_candidates)} done={len(profile_completed)} pending={len(pending_profiles)}")

    if pending_profiles:
        async def _run_profiles():
            client = _get_async_client()
            sem = asyncio.Semaphore(args.concurrency)
            results = []

            async def _process(item):
                messages = _build_messages(item)
                raw = await async_llm_call(client, args.model, messages,
                                           temperature=args.temperature, semaphore=sem)
                return _parse_profile(item, raw)

            tasks = [asyncio.create_task(_process(p)) for p in pending_profiles]
            with tqdm(total=len(pending_profiles), desc=f"{STEP}_profiles") as pbar:
                for fut in asyncio.as_completed(tasks):
                    parsed = await fut
                    if parsed is not None:
                        results.append(parsed)
                        profile_completed[parsed["scenario_id"]] = parsed
                        if len(results) % SAVE_EVERY_N == 0:
                            checkpoint_json(list(profile_completed.values()), args.output)
                    pbar.update(1)
            return results

        new_profiles = asyncio.run(_run_profiles())
        for p in new_profiles:
            profile_completed[p["scenario_id"]] = p
        checkpoint_json(list(profile_completed.values()), args.output)

    ordered = [profile_completed[item["scenario_id"]] for item in profile_candidates if item["scenario_id"] in profile_completed]
    checkpoint_json(ordered, args.output)
    print_step_done(STEP, len(ordered), args.output)


if __name__ == "__main__":
    main()
