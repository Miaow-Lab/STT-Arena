from __future__ import annotations

import ast
import json
import re
from copy import deepcopy
from typing import Any, Dict, List, Tuple


_SAFE_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "next": next,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}


def check_function_code(code_str: str) -> bool:
    try:
        tree = ast.parse(code_str)
    except SyntaxError:
        return False

    function_defs = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if len(function_defs) != 1:
        return False
    if function_defs[0].name != "check_func":
        return False

    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            continue
        if isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant) and isinstance(node.value.value, str):
            continue
        return False
    return True


def run_check_function(function_code: str, final_state: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    if not isinstance(final_state, dict):
        return False, {"error": "final_state must be a dict"}
    if not check_function_code(function_code):
        return False, {"error": "invalid check function code"}

    global_scope = {
        "__builtins__": _SAFE_BUILTINS,
        "json": json,
        "re": re,
    }
    local_scope: Dict[str, Any] = {}
    try:
        exec(function_code, global_scope, local_scope)
    except Exception as exc:
        return False, {"error": f"compile failed: {exc}"}

    func = local_scope.get("check_func") or global_scope.get("check_func")
    if not callable(func):
        return False, {"error": "check_func is not callable"}

    try:
        result = func(deepcopy(final_state))
    except Exception as exc:
        return False, {"error": f"runtime failed: {exc}"}

    if not isinstance(result, bool):
        return False, {"error": "check_func must return bool"}
    return result, {"result": result}


def evaluate_check_functions(check_functions: Any, final_state: Dict[str, Any]) -> Tuple[float, int, int, Dict[str, Any]]:
    if not isinstance(check_functions, list):
        return 0.0, 0, 0, {"error": "check_functions must be a list"}

    total = len(check_functions)
    if total == 0:
        return 0.0, 0, 0, {
            "summary": {"matched": 0, "total": 0, "score": 0.0},
            "items": [],
        }

    matched = 0
    item_results: List[Dict[str, Any]] = []
    for raw_item in check_functions:
        if not isinstance(raw_item, dict):
            item_results.append({"passed": False, "error": "invalid check function item", "item": raw_item})
            continue

        check_item = str(raw_item.get("check_item", "")).strip()
        function_code = str(raw_item.get("function_code", raw_item.get("check_func", ""))).strip()
        passed, details = run_check_function(function_code, final_state)
        if passed:
            matched += 1
        item_results.append(
            {
                "check_item": check_item,
                "passed": passed,
                "error": details.get("error"),
            }
        )

    score = round(matched / total, 4) if total else 0.0
    return score, matched, total, {
        "summary": {"matched": matched, "total": total, "score": score},
        "items": item_results,
    }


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