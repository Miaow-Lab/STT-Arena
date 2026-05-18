"""Helpers for executing generated benchmark check functions."""

from __future__ import annotations

import ast
from inspect import signature
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Tuple


def _make_env(final_state: Dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(**final_state)


def _extract_function_name(code: str) -> str:
    tree = ast.parse(code)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            return node.name
    raise ValueError("No function definition found")


def _normalize_passed(result: Any) -> Tuple[bool, Dict[str, Any]]:
    if isinstance(result, dict):
        passed = bool(result.get("passed"))
        return passed, result
    if isinstance(result, bool):
        return result, {"passed": result}
    return False, {"passed": False, "raw_result": result}


def _extract_function_code(item: Any) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        return str(item.get("function_code", "")).strip()
    return ""


def _call_check_function(func, final_state: Dict[str, Any], env: SimpleNamespace):
    try:
        params = list(signature(func).parameters.keys())
    except Exception:
        params = []

    if params:
        return func(final_state) if params[0] == "final_state" else func(env)

    try:
        return func(final_state)
    except Exception:
        return func(env)


def evaluate_check_functions(
    check_functions: Iterable[Any],
    final_state: Dict[str, Any],
) -> Tuple[float, int, int, Dict[str, Any]]:
    functions = [code for code in (_extract_function_code(item) for item in (check_functions or [])) if code]
    if not functions:
        return 0.0, 0, 0, {"error": "No check functions provided"}

    env = _make_env(final_state)
    matched_count = 0
    details: List[Dict[str, Any]] = []

    for index, code in enumerate(functions, 1):
        namespace: Dict[str, Any] = {}
        try:
            exec(code, namespace)
            function_name = _extract_function_name(code)
            result = _call_check_function(namespace[function_name], final_state, env)
            passed, payload = _normalize_passed(result)
            matched_count += int(passed)
            details.append({
                "index": index,
                "function_name": function_name,
                "passed": passed,
                "result": payload,
            })
        except Exception as exc:
            details.append(
                {
                    "index": index,
                    "passed": False,
                    "error": str(exc),
                }
            )

    total_count = len(functions)
    score = matched_count / total_count if total_count else 0.0
    return score, matched_count, total_count, {"details": details}
