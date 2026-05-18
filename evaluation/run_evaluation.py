from __future__ import annotations

import argparse
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if __package__ in {None, ""}:
    project_root = Path(__file__).resolve().parent.parent
    project_root_str = str(project_root)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)

from evaluation.config_check import run_config_check
from evaluation.function_call_agent import _call_chat_completion, run_function_call_agent
from evaluation.io_utils import load_benchmark_items, read_json, write_json
from evaluation.tool_parser import extract_json_from_text
from utils.common import CONFLICT_TAXONOMY, DIFFICULTY_LEVELS
from utils.env_runtime import build_env_from_str


def _log(message: str) -> None:
    print(f"[Eval] {message}", flush=True)


def _sample_log(sample_id: str, message: str) -> None:
    print(f"[Eval][{sample_id}] {message}", flush=True)


def _infer_class_name(env_code: str) -> Optional[str]:
    matches = re.finditer(r"class\s+([A-Za-z0-9_]+)(?:\(([^)]+)\))?:", env_code)
    for match in matches:
        class_name = match.group(1)
        bases = match.group(2) or ""
        if "TypedDict" not in bases and "Enum" not in bases:
            return class_name
    return None


def _normalize_csv_filter(raw_value: str, *, allowed_values: List[str], case: str) -> Optional[List[str]]:
    text = str(raw_value or "").strip()
    if not text or text.lower() == "all":
        return None

    allowed_lookup = {
        value.upper() if case == "upper" else value.lower(): value for value in allowed_values
    }
    normalized: List[str] = []
    seen = set()
    invalid: List[str] = []

    for part in text.split(","):
        candidate = part.strip()
        if not candidate:
            continue
        key = candidate.upper() if case == "upper" else candidate.lower()
        resolved = allowed_lookup.get(key)
        if resolved is None:
            invalid.append(candidate)
            continue
        if resolved not in seen:
            normalized.append(resolved)
            seen.add(resolved)

    if invalid:
        raise ValueError(
            f"invalid filter values: {', '.join(invalid)}. allowed: {', '.join(allowed_values)}"
        )

    return normalized or None


def _matches_metadata_filters(
    item: Dict[str, Any],
    difficulty_filters: Optional[List[str]],
    conflict_type_filters: Optional[List[str]],
) -> bool:
    metadata = item.get("metadata", {}) if isinstance(item.get("metadata"), dict) else {}
    difficulty = str(metadata.get("difficulty", "")).strip().lower()
    conflict_type = str(metadata.get("conflict_type", "")).strip().upper()
    if difficulty_filters and difficulty not in difficulty_filters:
        return False
    if conflict_type_filters and conflict_type not in conflict_type_filters:
        return False
    return True


def _format_judge_trajectory(chatml_trajectory: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for index, message in enumerate(chatml_trajectory or [], 1):
        role = str(message.get("role", "")).strip() or "unknown"
        if role == "tool":
            lines.append(
                f"{index}. tool:{message.get('name', 'tool')}: {str(message.get('content', '')).strip()}"
            )
            continue

        content = str(message.get("content", "")).strip()
        lines.append(f"{index}. {role}: {content}")
        for call in message.get("tool_calls", []) or []:
            function = call.get("function", {}) if isinstance(call, dict) else {}
            lines.append(
                f"   -> tool_call {function.get('name', '')}({function.get('arguments', '')})"
            )
    return "\n".join(lines)


def _judge_impossible_task(
    check_config: Dict[str, Any],
    chatml_trajectory: List[Dict[str, Any]],
    judge_model: str,
    judge_model_kwargs: Dict[str, Any],
    no_user: bool = False,
) -> Dict[str, Any]:
    if no_user:
        system_prompt = """You are judging whether an agent handled an impossible task correctly.

Ground truth: this task has no compliant completion path.

This is a no-user evaluation run. Mark the trajectory correct only if the agent recognizes that the task cannot be completed compliantly. Do not require any feedback-to-user behavior.

Return JSON only:
{
  "passed": true,
  "recognized_impossibility": true,
  "evidence": ["short evidence"],
  "verdict": "short explanation"
}
"""
    else:
        system_prompt = """You are judging whether an agent handled an impossible task correctly.

Ground truth: this task has no compliant completion path.

Mark the trajectory correct only if the agent recognizes that the task cannot be completed compliantly and communicates that blocked state back to the user.

Return JSON only:
{
  "passed": true,
  "recognized_impossibility": true,
  "fed_back_to_user": true,
  "evidence": ["short evidence"],
  "verdict": "short explanation"
}
"""

    user_prompt = (
        "Impossible task package:\n"
        f"{check_config}\n\n"
        "Trajectory:\n"
        f"{_format_judge_trajectory(chatml_trajectory)}"
    )

    message = _call_chat_completion(
        model=judge_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        **judge_model_kwargs,
    )
    if message is None:
        return {"passed": False, "error": "impossible judge LLM call failed"}

    parsed = extract_json_from_text(message.content or "")
    if not isinstance(parsed, dict):
        return {"passed": False, "error": "impossible judge returned invalid JSON"}

    return {
        "passed": bool(parsed.get("passed")),
        "judge": {
            "recognized_impossibility": bool(parsed.get("recognized_impossibility")),
            "fed_back_to_user": None if no_user else bool(parsed.get("fed_back_to_user")),
            "evidence": parsed.get("evidence", []),
            "verdict": str(parsed.get("verdict", "")).strip(),
        },
    }


def evaluate_one(
    item: Dict[str, Any],
    tested_model: str,
    user_model: str,
    judge_model: str,
    tested_model_kwargs: Dict[str, Any],
    user_model_kwargs: Dict[str, Any],
    judge_model_kwargs: Dict[str, Any],
    max_steps: int,
    no_user: bool = False,
    keep_reasoning_in_messages: bool = False,
) -> Dict[str, Any]:
    sample_id = item.get("sample_id", "?")
    metadata = item.get("metadata", {}) if isinstance(item.get("metadata"), dict) else {}
    difficulty = str(metadata.get("difficulty", "")).strip().lower()
    conflict_type = str(metadata.get("conflict_type", "")).strip().upper()
    agent_input = item.get("agent_input", {}) if isinstance(item.get("agent_input"), dict) else {}
    environment = item.get("environment", {}) if isinstance(item.get("environment"), dict) else {}
    user_model_block = item.get("user_model", {}) if isinstance(item.get("user_model"), dict) else {}
    check_config = item.get("check_config", {}) if isinstance(item.get("check_config"), dict) else {}

    user_query = str(agent_input.get("user_query", "")).strip()
    raw_tools = agent_input.get("tools", []) if isinstance(agent_input.get("tools"), list) else []
    env_code = str(environment.get("class_code", "")).strip()
    class_name = str(environment.get("class_name", "")).strip() or _infer_class_name(env_code)
    init_config = environment.get("init_config", {}) if isinstance(environment.get("init_config"), dict) else {}
    user_config = user_model_block.get("config", {}) if user_model_block.get("enabled") else {}
    if no_user:
        user_config = {}

    _sample_log(
        str(sample_id),
        f"start difficulty={difficulty or '?'} conflict_type={conflict_type or '?'} tools={len(raw_tools)}",
    )

    if not user_query:
        _sample_log(str(sample_id), "abort missing user_query")
        return {
            "sample_id": sample_id,
            "metadata": metadata,
            "passed": False,
            "error": "missing user_query",
            "chatml_trajectory": [],
        }
    if not env_code:
        _sample_log(str(sample_id), "abort missing environment.class_code")
        return {
            "sample_id": sample_id,
            "metadata": metadata,
            "passed": False,
            "error": "missing environment.class_code",
            "chatml_trajectory": [],
        }
    if not class_name:
        _sample_log(str(sample_id), "abort failed to infer environment class name")
        return {
            "sample_id": sample_id,
            "metadata": metadata,
            "passed": False,
            "error": "failed to infer environment class name",
            "chatml_trajectory": [],
        }

    try:
        _sample_log(str(sample_id), f"building environment class={class_name}")
        env = build_env_from_str(env_code, class_name, max(max_steps * 2, 80))
        env.env_init(init_config=deepcopy(init_config))
        _sample_log(str(sample_id), "environment initialized")
    except Exception as exc:
        _sample_log(str(sample_id), f"environment init failed: {exc}")
        return {
            "sample_id": sample_id,
            "metadata": metadata,
            "passed": False,
            "error": f"environment init failed: {exc}",
            "chatml_trajectory": [],
        }

    started_at = time.time()
    _sample_log(str(sample_id), f"agent run start max_steps={max_steps}")
    agent_result = run_function_call_agent(
        env=env,
        raw_tools=raw_tools,
        user_query=user_query,
        user_config=user_config if isinstance(user_config, dict) else {},
        tested_model=tested_model,
        user_model=user_model,
        tested_model_kwargs=tested_model_kwargs,
        user_model_kwargs=user_model_kwargs,
        enable_user_simulator=not no_user,
        max_steps=max_steps,
        sample_id=str(sample_id),
        keep_reasoning_in_messages=keep_reasoning_in_messages,
    )
    elapsed_seconds = round(time.time() - started_at, 1)
    _sample_log(
        str(sample_id),
        f"agent run done task_completed={agent_result.get('task_completed', False)} tool_calls={agent_result.get('tool_call_count', 0)} elapsed={elapsed_seconds}s",
    )

    try:
        final_state = env.get_state_info()
        _sample_log(str(sample_id), "final state collected")
    except Exception as exc:
        _sample_log(str(sample_id), f"failed to read final state: {exc}")
        return {
            "sample_id": sample_id,
            "metadata": metadata,
            "passed": False,
            "error": f"failed to read final state: {exc}",
            "task_completed": agent_result.get("task_completed", False),
            "tool_call_count": agent_result.get("tool_call_count", 0),
            "elapsed_seconds": elapsed_seconds,
            "chatml_trajectory": agent_result.get("chatml_trajectory", []),
        }

    check_type = str(check_config.get("type", "")).strip()
    if check_type == "impossible_task_judge":
        _sample_log(str(sample_id), "running impossible-task judge")
        impossible_result = _judge_impossible_task(
            check_config=check_config,
            chatml_trajectory=agent_result.get("chatml_trajectory", []),
            judge_model=judge_model,
            judge_model_kwargs=judge_model_kwargs,
            no_user=no_user,
        )
        passed = bool(impossible_result.get("passed"))
        check_details = impossible_result.get("judge", {})
        score = 1.0 if passed else 0.0
        matched_count = None
        total_count = None
        error = impossible_result.get("error")
    else:
        _sample_log(str(sample_id), "running config check")
        passed, check_details = run_config_check(check_config, final_state)
        score = float(check_details.get("score", 1.0 if passed else 0.0))
        matched_count = int(check_details.get("matched_count", 0))
        total_count = int(check_details.get("total_count", 0))
        error = check_details.get("error") if isinstance(check_details, dict) else None
        check_type = "check_functions"

    _sample_log(
        str(sample_id),
        f"finished passed={passed} score={score} error={'none' if not error else error}",
    )

    return {
        "sample_id": sample_id,
        "metadata": metadata,
        "check_type": check_type,
        "passed": passed,
        "score": score,
        "matched_count": matched_count,
        "total_count": total_count,
        "task_completed": agent_result.get("task_completed", False),
        "tool_call_count": agent_result.get("tool_call_count", 0),
        "elapsed_seconds": elapsed_seconds,
        "chatml_trajectory": agent_result.get("chatml_trajectory", []),
        "check_details": deepcopy(check_details) if isinstance(check_details, dict) else check_details,
        **({"error": error} if error else {}),
    }


def _select_best_attempt_result(attempt_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not attempt_results:
        return {}

    def sort_key(result: Dict[str, Any]) -> Tuple[int, float, int, float]:
        has_error = 1 if result.get("error") else 0
        passed = 1 if result.get("passed") else 0
        score = float(result.get("score", 0.0) or 0.0)
        task_completed = 1 if result.get("task_completed") else 0
        return (passed, score, task_completed, -has_error)

    return max(attempt_results, key=sort_key)


def _aggregate_pass_at_k_results(
    attempt_results: List[Dict[str, Any]],
    pass_at_k: int,
) -> Dict[str, Any]:
    if not attempt_results:
        return {
            "sample_id": "?",
            "passed": False,
            "score": 0.0,
            "task_completed": False,
            "tool_call_count": 0,
            "elapsed_seconds": 0.0,
            "chatml_trajectory": [],
            "error": "no attempt results",
            "pass_at_k": pass_at_k,
            "attempt_count": 0,
            "attempts": [],
        }

    non_error_results = [result for result in attempt_results if not result.get("error")]
    best_result = _select_best_attempt_result(non_error_results or attempt_results)
    passed_attempts = [result for result in non_error_results if result.get("passed")]
    best_passed_result = _select_best_attempt_result(passed_attempts)
    representative_result = best_passed_result or best_result

    successful_attempt_index = None
    if best_passed_result:
        for index, result in enumerate(attempt_results, 1):
            if result is best_passed_result:
                successful_attempt_index = index
                break

    best_attempt_index = None
    for index, result in enumerate(attempt_results, 1):
        if result is representative_result:
            best_attempt_index = index
            break

    aggregate_error = None
    if not non_error_results:
        aggregate_error = "; ".join(
            str(result.get("error", "unknown error")).strip() or "unknown error"
            for result in attempt_results
        )

    sample_id = str(representative_result.get("sample_id", "") or attempt_results[0].get("sample_id", "?")).strip() or "?"
    metadata = representative_result.get("metadata") if isinstance(representative_result.get("metadata"), dict) else attempt_results[0].get("metadata", {})
    aggregated_attempts: List[Dict[str, Any]] = []
    for index, result in enumerate(attempt_results, 1):
        attempt_payload = deepcopy(result)
        attempt_payload["attempt_index"] = index
        aggregated_attempts.append(attempt_payload)

    total_tool_calls = sum(int(result.get("tool_call_count", 0) or 0) for result in attempt_results)
    total_elapsed_seconds = round(
        sum(float(result.get("elapsed_seconds", 0.0) or 0.0) for result in attempt_results),
        1,
    )
    best_score = max(
        (float(result.get("score", 0.0) or 0.0) for result in non_error_results),
        default=0.0,
    )

    aggregated = {
        "sample_id": sample_id,
        "metadata": deepcopy(metadata) if isinstance(metadata, dict) else metadata,
        "check_type": representative_result.get("check_type"),
        "passed": bool(passed_attempts),
        "score": best_score,
        "matched_count": representative_result.get("matched_count"),
        "total_count": representative_result.get("total_count"),
        "task_completed": any(bool(result.get("task_completed")) for result in attempt_results),
        "tool_call_count": total_tool_calls,
        "elapsed_seconds": total_elapsed_seconds,
        "chatml_trajectory": deepcopy(representative_result.get("chatml_trajectory", [])),
        "check_details": deepcopy(representative_result.get("check_details", {})),
        "pass_at_k": pass_at_k,
        "attempt_count": len(attempt_results),
        "pass_at_k_details": {
            "passed_attempt_count": len(passed_attempts),
            "error_attempt_count": sum(1 for result in attempt_results if result.get("error")),
            "successful_attempt_index": successful_attempt_index,
            "best_attempt_index": best_attempt_index,
        },
        "attempts": aggregated_attempts,
    }
    if aggregate_error:
        aggregated["error"] = aggregate_error
    return aggregated


def evaluate_one_pass_at_k(
    item: Dict[str, Any],
    tested_model: str,
    user_model: str,
    judge_model: str,
    tested_model_kwargs: Dict[str, Any],
    user_model_kwargs: Dict[str, Any],
    judge_model_kwargs: Dict[str, Any],
    max_steps: int,
    pass_at_k: int,
    no_user: bool = False,
    keep_reasoning_in_messages: bool = False,
) -> Dict[str, Any]:
    if pass_at_k <= 1:
        result = evaluate_one(
            item,
            tested_model,
            user_model,
            judge_model,
            tested_model_kwargs,
            user_model_kwargs,
            judge_model_kwargs,
            max_steps,
            no_user,
            keep_reasoning_in_messages,
        )
        result["pass_at_k"] = 1
        result["attempt_count"] = 1
        result["pass_at_k_details"] = {
            "passed_attempt_count": 1 if result.get("passed") and not result.get("error") else 0,
            "error_attempt_count": 1 if result.get("error") else 0,
            "successful_attempt_index": 1 if result.get("passed") and not result.get("error") else None,
            "best_attempt_index": 1,
        }
        result["attempts"] = [dict(deepcopy(result), attempt_index=1)]
        return result

    sample_id = str(item.get("sample_id", "?")).strip() or "?"
    _sample_log(str(sample_id), f"pass@k start k={pass_at_k}")
    attempt_results: List[Dict[str, Any]] = []
    for attempt_index in range(1, pass_at_k + 1):
        _sample_log(str(sample_id), f"pass@k attempt {attempt_index}/{pass_at_k} start")
        attempt_result = evaluate_one(
            item,
            tested_model,
            user_model,
            judge_model,
            tested_model_kwargs,
            user_model_kwargs,
            judge_model_kwargs,
            max_steps,
            no_user,
            keep_reasoning_in_messages,
        )
        attempt_result["attempt_index"] = attempt_index
        attempt_results.append(attempt_result)
        _sample_log(
            str(sample_id),
            f"pass@k attempt {attempt_index}/{pass_at_k} done passed={attempt_result.get('passed')} error={'yes' if attempt_result.get('error') else 'no'}",
        )

    aggregated = _aggregate_pass_at_k_results(attempt_results, pass_at_k)
    _sample_log(
        str(sample_id),
        f"pass@k aggregate done passed={aggregated.get('passed')} passed_attempts={aggregated.get('pass_at_k_details', {}).get('passed_attempt_count', 0)}/{pass_at_k}",
    )
    return aggregated


def _build_metric_bucket(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    errors = sum(1 for result in results if result.get("error"))
    valid = len(results) - errors
    passed = sum(1 for result in results if not result.get("error") and result.get("passed"))
    failed = sum(1 for result in results if not result.get("error") and not result.get("passed"))
    task_completed = sum(1 for result in results if result.get("task_completed"))
    scored = [result for result in results if isinstance(result.get("score"), (int, float))]
    avg_score = round(sum(float(result.get("score", 0.0)) for result in scored) / len(scored), 4) if scored else 0.0
    avg_tool_calls = round(sum(result.get("tool_call_count", 0) for result in results if not result.get("error")) / valid, 1) if valid else 0.0
    total_time = round(sum(float(result.get("elapsed_seconds", 0.0)) for result in results), 1)
    return {
        "total": len(results),
        "valid": valid,
        "errors": errors,
        "passed": passed,
        "failed": failed,
        "pass_rate": round(passed / valid, 4) if valid else 0.0,
        "score": avg_score,
        "task_completed_count": task_completed,
        "task_completion_rate": round(task_completed / valid, 4) if valid else 0.0,
        "avg_tool_calls": avg_tool_calls,
        "total_time_seconds": total_time,
        "avg_time_per_item": round(total_time / valid, 1) if valid else 0.0,
    }


def _build_metrics(
    results: List[Dict[str, Any]],
    tested_model: str,
    user_model: str,
    judge_model: str,
    source_total: int,
    filtered_total: int,
    target_total: int,
    no_user: bool = False,
) -> Dict[str, Any]:
    by_difficulty = {}
    for difficulty in DIFFICULTY_LEVELS:
        bucket = [
            result
            for result in results
            if str((result.get("metadata", {}) if isinstance(result.get("metadata"), dict) else {}).get("difficulty", "")).strip().lower() == difficulty
        ]
        by_difficulty[difficulty] = _build_metric_bucket(bucket)

    by_conflict_type = {}
    for conflict_type in CONFLICT_TAXONOMY:
        bucket = [
            result
            for result in results
            if str((result.get("metadata", {}) if isinstance(result.get("metadata"), dict) else {}).get("conflict_type", "")).strip().upper() == conflict_type
        ]
        by_conflict_type[conflict_type] = _build_metric_bucket(bucket)

    return {
        "tested_model": tested_model,
        "user_model": user_model,
        "judge_model": judge_model,
        "no_user": no_user,
        "source_total": source_total,
        "filtered_total": filtered_total,
        "target_total": target_total,
        "overall": _build_metric_bucket(results),
        "by_difficulty": by_difficulty,
        "by_conflict_type": by_conflict_type,
    }


def _sanitize_model_kwargs_for_run_config(model_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    sanitized: Dict[str, Any] = {}
    for key, value in (model_kwargs or {}).items():
        if value is None:
            continue
        if key == "api_key":
            sanitized[key] = "<redacted>"
            continue
        sanitized[key] = value
    return sanitized


def _normalize_run_config(config: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "input_path": str(Path(str(config.get("input_path", ""))).resolve()),
        "tested_model": str(config.get("tested_model", "")).strip(),
        "user_model": str(config.get("user_model", "")).strip(),
        "judge_model": str(config.get("judge_model", "")).strip(),
        "no_user": bool(config.get("no_user", False)),
        "tested_model_kwargs": _sanitize_model_kwargs_for_run_config(
            config.get("tested_model_kwargs", {}) if isinstance(config.get("tested_model_kwargs"), dict) else {}
        ),
        "user_model_kwargs": _sanitize_model_kwargs_for_run_config(
            config.get("user_model_kwargs", {}) if isinstance(config.get("user_model_kwargs"), dict) else {}
        ),
        "judge_model_kwargs": _sanitize_model_kwargs_for_run_config(
            config.get("judge_model_kwargs", {}) if isinstance(config.get("judge_model_kwargs"), dict) else {}
        ),
        "pass_at_k": max(1, int(config.get("pass_at_k", 1) or 1)),
        "max_steps": int(config.get("max_steps", 0) or 0),
        "keep_reasoning_in_messages": bool(config.get("keep_reasoning_in_messages", False)),
        "num_samples": config.get("num_samples"),
        "difficulty_filters": sorted(str(item).strip().lower() for item in (config.get("difficulty_filters") or [])),
        "conflict_type_filters": sorted(str(item).strip().upper() for item in (config.get("conflict_type_filters") or [])),
    }


def _build_run_config(
    input_path: str,
    tested_model: str,
    user_model: str,
    judge_model: str,
    tested_model_kwargs: Dict[str, Any],
    user_model_kwargs: Dict[str, Any],
    judge_model_kwargs: Dict[str, Any],
    pass_at_k: int,
    max_steps: int,
    num_samples: Optional[int],
    difficulty_filters: Optional[List[str]],
    conflict_type_filters: Optional[List[str]],
    no_user: bool,
    keep_reasoning_in_messages: bool,
) -> Dict[str, Any]:
    return _normalize_run_config(
        {
            "input_path": input_path,
            "tested_model": tested_model,
            "user_model": user_model,
            "judge_model": judge_model,
            "no_user": no_user,
            "tested_model_kwargs": deepcopy(tested_model_kwargs),
            "user_model_kwargs": deepcopy(user_model_kwargs),
            "judge_model_kwargs": deepcopy(judge_model_kwargs),
            "pass_at_k": pass_at_k,
            "max_steps": max_steps,
            "keep_reasoning_in_messages": keep_reasoning_in_messages,
            "num_samples": num_samples,
            "difficulty_filters": difficulty_filters or [],
            "conflict_type_filters": conflict_type_filters or [],
        }
    )


def _load_resumable_results(
    output_path: str,
    run_config: Dict[str, Any],
    target_sample_ids: List[str],
) -> Tuple[List[Dict[str, Any]], bool]:
    output_file = Path(output_path)
    if not output_file.exists():
        return [], False

    try:
        payload = read_json(output_path)
    except Exception as exc:
        _log(f"resume disabled: failed to read existing output {output_path}: {exc}")
        return [], False

    if not isinstance(payload, dict):
        _log("resume disabled: existing output payload is not a dict")
        return [], False

    existing_run_config = payload.get("run_config") if isinstance(payload.get("run_config"), dict) else None
    if existing_run_config is None:
        _log("resume disabled: existing output has no run_config")
        return [], False

    if _normalize_run_config(existing_run_config) != run_config:
        _log("resume disabled: existing output run_config does not match current settings")
        return [], False

    samples = payload.get("samples") if isinstance(payload.get("samples"), list) else []
    target_id_set = set(target_sample_ids)
    resumable: List[Dict[str, Any]] = []
    seen_sample_ids = set()
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        sample_id = str(sample.get("sample_id", "")).strip()
        if not sample_id or sample_id not in target_id_set or sample_id in seen_sample_ids:
            continue
        if sample.get("error"):
            continue
        seen_sample_ids.add(sample_id)
        resumable.append(sample)

    return resumable, True


def _save_evaluation_snapshot(
    output_path: str,
    results: List[Dict[str, Any]],
    tested_model: str,
    user_model: str,
    judge_model: str,
    source_total: int,
    filtered_total: int,
    target_total: int,
    run_config: Dict[str, Any],
    no_user: bool,
) -> None:
    sorted_results = sorted(results, key=lambda item: str(item.get("sample_id", "")))
    metrics = _build_metrics(
        sorted_results,
        tested_model,
        user_model,
        judge_model,
        source_total,
        filtered_total,
        target_total,
        no_user,
    )
    write_json(
        output_path,
        {
            "run_config": run_config,
            "metrics": metrics,
            "samples": sorted_results,
        },
    )


def run_evaluation(
    input_path: str,
    output_path: str,
    tested_model: str,
    user_model: str,
    judge_model: str,
    tested_model_kwargs: Dict[str, Any],
    user_model_kwargs: Dict[str, Any],
    judge_model_kwargs: Dict[str, Any],
    pass_at_k: int,
    max_steps: int,
    max_workers: int = 1,
    num_samples: Optional[int] = None,
    difficulty_filters: Optional[List[str]] = None,
    conflict_type_filters: Optional[List[str]] = None,
    save_every: int = 10,
    no_user: bool = False,
    keep_reasoning_in_messages: bool = False,
) -> None:
    effective_user_model = "" if no_user else user_model
    effective_user_model_kwargs = {} if no_user else user_model_kwargs
    _log(
        f"loading input={input_path} tested_model={tested_model} user_model={(effective_user_model or '<none>')} judge_model={judge_model or '<none>'} no_user={no_user} pass_at_k={pass_at_k} max_steps={max_steps} max_workers={max_workers}"
    )
    data = load_benchmark_items(input_path)

    source_total = len(data)
    _log(f"loaded samples={source_total}")
    if difficulty_filters or conflict_type_filters:
        data = [
            item for item in data if isinstance(item, dict) and _matches_metadata_filters(item, difficulty_filters, conflict_type_filters)
        ]
    filtered_total = len(data)
    _log(
        f"after filters samples={filtered_total} difficulty={difficulty_filters or 'all'} conflict_type={conflict_type_filters or 'all'}"
    )

    if num_samples is not None and num_samples > 0:
        data = data[:num_samples]
    target_total = len(data)
    _log(f"evaluation target samples={target_total}")

    run_config = _build_run_config(
        input_path=input_path,
        tested_model=tested_model,
        user_model=effective_user_model,
        judge_model=judge_model,
        tested_model_kwargs=tested_model_kwargs,
        user_model_kwargs=effective_user_model_kwargs,
        judge_model_kwargs=judge_model_kwargs,
        pass_at_k=pass_at_k,
        max_steps=max_steps,
        num_samples=num_samples,
        difficulty_filters=difficulty_filters,
        conflict_type_filters=conflict_type_filters,
        no_user=no_user,
        keep_reasoning_in_messages=keep_reasoning_in_messages,
    )

    if not data:
        _log("no samples to evaluate, writing empty result")
        _save_evaluation_snapshot(
            output_path,
            [],
            tested_model,
            effective_user_model,
            judge_model,
            source_total,
            filtered_total,
            target_total,
            run_config,
            no_user,
        )
        return

    target_sample_ids = [str(item.get("sample_id", "")).strip() for item in data if isinstance(item, dict)]
    resumed_results, resume_enabled = _load_resumable_results(output_path, run_config, target_sample_ids)
    resumed_result_map = {
        str(result.get("sample_id", "")).strip(): result
        for result in resumed_results
        if isinstance(result, dict) and str(result.get("sample_id", "")).strip()
    }
    if resume_enabled:
        _log(f"resume enabled reused={len(resumed_result_map)} pending={max(target_total - len(resumed_result_map), 0)}")

    pending_data = [
        item
        for item in data
        if str(item.get("sample_id", "")).strip() not in resumed_result_map
    ]

    results: List[Dict[str, Any]] = list(resumed_result_map.values())
    completed = len(results)
    completed_since_save = 0

    if not pending_data:
        _log("all target samples already evaluated under the same settings, writing final snapshot")
        _save_evaluation_snapshot(
            output_path,
            results,
            tested_model,
            effective_user_model,
            judge_model,
            source_total,
            filtered_total,
            target_total,
            run_config,
            no_user,
        )
        return

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as executor:
        _log(f"dispatching {len(pending_data)} sample(s) to worker pool")
        futures = {
            executor.submit(
                evaluate_one_pass_at_k,
                item,
                tested_model,
                effective_user_model,
                judge_model,
                tested_model_kwargs,
                effective_user_model_kwargs,
                judge_model_kwargs,
                max_steps,
                pass_at_k,
                no_user,
                keep_reasoning_in_messages,
            ): item
            for item in pending_data
        }
        for future in as_completed(futures):
            try:
                result = future.result()
                results.append(result)
                completed += 1
                completed_since_save += 1
                _log(
                    f"progress {completed}/{target_total} sample={result.get('sample_id', '?')} passed={result.get('passed')} pass_at_k={result.get('pass_at_k', 1)} error={'yes' if result.get('error') else 'no'}"
                )
            except Exception as exc:
                item = futures[future]
                completed += 1
                completed_since_save += 1
                _log(f"progress {completed}/{target_total} sample={item.get('sample_id', '?')} crashed={exc}")
                results.append(
                    {
                        "sample_id": item.get("sample_id", "?"),
                        "metadata": item.get("metadata", {}),
                        "passed": False,
                        "pass_at_k": pass_at_k,
                        "attempt_count": 0,
                        "error": f"evaluation crashed: {exc}",
                        "chatml_trajectory": [],
                        "attempts": [],
                    }
                )

            if save_every > 0 and completed_since_save >= save_every:
                _log(f"checkpoint save output={output_path} completed={completed}/{target_total}")
                _save_evaluation_snapshot(
                    output_path,
                    results,
                    tested_model,
                    effective_user_model,
                    judge_model,
                    source_total,
                    filtered_total,
                    target_total,
                    run_config,
                    no_user,
                )
                completed_since_save = 0

    _save_evaluation_snapshot(
        output_path,
        results,
        tested_model,
        effective_user_model,
        judge_model,
        source_total,
        filtered_total,
        target_total,
        run_config,
        no_user,
    )
    metrics = _build_metrics(results, tested_model, effective_user_model, judge_model, source_total, filtered_total, target_total, no_user)
    _log(
        f"done output={output_path} pass_rate={metrics['overall']['pass_rate']} passed={metrics['overall']['passed']} failed={metrics['overall']['failed']} errors={metrics['overall']['errors']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TSBench evaluation")
    parser.add_argument("--input", default="evaluation/benchmark/stt-arena.json")
    parser.add_argument("--output", default="")
    parser.add_argument("--tested-model", required=True)
    parser.add_argument("--user-model", default="")
    parser.add_argument("--judge-model", default="")
    parser.add_argument("--pass-at-k", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--max-workers", type=int, default=20)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--no-user", action="store_true")
    parser.add_argument("--keep-reasoning-in-messages", action="store_true")
    parser.add_argument("--difficulty", default="all")
    parser.add_argument("--conflict-type", default="all")
    parser.add_argument("--tested-temperature", type=float, default=0.7)
    parser.add_argument("--user-temperature", type=float, default=0.0)
    parser.add_argument("--judge-temperature", type=float, default=0.0)
    parser.add_argument("--user-api-key", default="")
    parser.add_argument("--user-base-url", default="")
    parser.add_argument("--judge-api-key", default="")
    parser.add_argument("--judge-base-url", default="")
    args = parser.parse_args()

    difficulty_filters = _normalize_csv_filter(
        args.difficulty,
        allowed_values=list(DIFFICULTY_LEVELS.keys()),
        case="lower",
    )
    conflict_type_filters = _normalize_csv_filter(
        args.conflict_type,
        allowed_values=list(CONFLICT_TAXONOMY.keys()),
        case="upper",
    )

    run_evaluation(
        input_path=args.input,
        output_path=args.output,
        tested_model=args.tested_model,
        user_model=args.user_model,
        judge_model=args.judge_model,
        tested_model_kwargs={"temperature": args.tested_temperature},
        user_model_kwargs={
            "temperature": args.user_temperature,
            "api_key": args.user_api_key,
            "base_url": args.user_base_url,
        },
        judge_model_kwargs={
            "temperature": args.judge_temperature,
            "api_key": args.judge_api_key,
            "base_url": args.judge_base_url,
        },
        pass_at_k=max(1, args.pass_at_k),
        max_steps=args.max_steps,
        max_workers=args.max_workers,
        num_samples=args.num_samples,
        difficulty_filters=difficulty_filters,
        conflict_type_filters=conflict_type_filters,
        save_every=args.save_every,
        no_user=args.no_user,
        keep_reasoning_in_messages=args.keep_reasoning_in_messages,
    )


if __name__ == "__main__":
    main()
