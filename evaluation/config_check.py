from __future__ import annotations

from typing import Any, Dict, Tuple

from utils.check_function_utils import evaluate_check_functions


def run_config_check(check_config: Dict[str, Any], final_state: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    if not isinstance(check_config, dict):
        return False, {"type": "check_functions", "error": "check_config must be a dict"}
    if not isinstance(final_state, dict):
        return False, {"type": "check_functions", "error": "final_state must be a dict"}

    score, matched_count, total_count, diff = evaluate_check_functions(
        check_config.get("check_functions"),
        final_state,
    )
    if isinstance(diff, dict) and diff.get("error"):
        return False, {"type": "check_functions", "error": diff["error"]}

    return score >= 1.0, {
        "type": "check_functions",
        "score": score,
        "matched_count": matched_count,
        "total_count": total_count,
        "diff": diff,
    }
