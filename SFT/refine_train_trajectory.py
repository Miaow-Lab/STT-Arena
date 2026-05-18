"""Refine TSBench training trajectories with one constrained holistic LLM pass.

This script loads benchmark/final_train_data.json style items, groups each
trajectory into atomic message blocks, and asks an LLM to optimize the full
tool-use trajectory in one shot.

The LLM is only allowed to reorder or delete existing blocks. It cannot create
new tool calls, new tool results, or new facts. The script reconstructs the
final message list from the selected original blocks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.io_utils import read_json_file
from utils.common import (
    SAVE_EVERY_N,
    add_temperature_arg,
    build_completed_map,
    build_llm_request_kwargs,
    build_ordered_results,
    checkpoint_json,
    clean_json,
    load_existing_items,
    print_item_event,
    print_runtime_event,
    print_step_banner,
    print_step_checkpoint,
    print_step_done,
    print_step_resume,
    render_prompt_json,
)

from tqdm import tqdm


def _llm_inference(*args: Any, **kwargs: Any) -> str:
    from utils.call_llm import llm_inference

    return llm_inference(*args, **kwargs)


SCRIPT_SCHEMA_VERSION = 3
STAGE_HOLISTIC = "holistic_refine"
STAGE_ALL = "all"
STAGE_ORDER = [STAGE_HOLISTIC]
DEFAULT_USER_PROMPT = "Return only the required JSON."

HOLISTIC_SYSTEM_PROMPT = """\
# Role
You are refining a training trajectory for a tool-using LLM in a dynamic environment.

# Goal
Choose the best ordered subset of existing trajectory blocks in a single pass.

# Optimization Priorities
1. Preserve factual correctness. Do not keep a final answer that is no longer supported by the retained observations.
2. Strengthen the causal chain after dynamic changes: detect the trigger, diagnose what changed, refresh state, then adapt.
3. Remove stale-plan execution, blind retries, duplicate reads, and redundant tool chatter when they do not add evidence.
4. Keep the minimum evidence needed to justify replanning, the adapted action, and the final outcome or impossibility claim.
5. Prefer coherent tool-use trajectories where each kept tool call has a clear purpose and the final assistant response is grounded.

# Hard Constraints
- You may only reorder or delete whole editable blocks.
- Never invent new facts, new messages, new tool calls, or new tool results.
- Never split a block or change the order of messages inside a block.
- Respect tool causality: keep prerequisite observations before dependent actions.
- Do not end on a bare tool result if there is a grounded assistant conclusion block available in the provided trajectory.
- If the trajectory contains both a premature conclusion and a later better-supported conclusion, prefer the better-supported one.

# Output
Return JSON only:
{
    "ordered_block_ids": ["B001", "B003", "B005"],
  "stage_notes": ["short English note"]
}
"""

LEGACY_STAGES = [
        "root_cause_diagnosis",
        "state_refresh",
        "post_adaptation_validation",
]


def _stage_field(stage: str) -> str:
    return f"trajectory_refine_{stage}_schema_version"


def _source_signature(item: Dict[str, Any]) -> str:
    stored = str(item.get("trajectory_refine_source_signature", "")).strip()
    if stored:
        return stored
    payload = {
        "tools": item.get("tools", []),
        "messages": item.get("messages", []),
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(encoded.encode("utf-8")).hexdigest()


def _key(item: Dict[str, Any]) -> str:
    explicit = str(item.get("trajectory_refine_item_key", "")).strip()
    if explicit:
        return explicit
    return _source_signature(item)


def _is_stage_done(item: Dict[str, Any], stage: str) -> bool:
    return int(item.get(_stage_field(stage), 0) or 0) >= SCRIPT_SCHEMA_VERSION


def _normalize_items(items: Any) -> List[Dict[str, Any]]:
    if isinstance(items, dict):
        items = list(items.values())
    if not isinstance(items, list):
        return []
    normalized: List[Dict[str, Any]] = []
    for raw_item in items:
        if not isinstance(raw_item, dict):
            continue
        item = deepcopy(raw_item)
        item.setdefault("tools", [])
        item.setdefault("messages", [])
        item["trajectory_refine_source_signature"] = _source_signature(item)
        item["trajectory_refine_item_key"] = _key(item)
        normalized.append(item)
    return normalized


def _merge_item(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            nested = dict(merged[key])
            nested.update(deepcopy(value))
            merged[key] = nested
        else:
            merged[key] = deepcopy(value)
    return merged


def _merge_items(base_items: List[Dict[str, Any]], override_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged_map: Dict[str, Dict[str, Any]] = {}
    ordered_keys: List[str] = []

    for item in base_items:
        item_key = _key(item)
        if not item_key:
            continue
        merged_map[item_key] = deepcopy(item)
        ordered_keys.append(item_key)

    for item in override_items:
        item_key = _key(item)
        if not item_key:
            continue
        if item_key in merged_map:
            merged_map[item_key] = _merge_item(merged_map[item_key], item)
        else:
            merged_map[item_key] = deepcopy(item)
            ordered_keys.append(item_key)

    return [merged_map[item_key] for item_key in ordered_keys]


def _safe_str(value: Any) -> str:
    return str(value or "").strip()


def _normalize_whitespace(text: Any) -> str:
    return " ".join(_safe_str(text).split())


def _truncate(text: Any, limit: int = 320) -> str:
    value = _normalize_whitespace(text)
    if len(value) <= limit:
        return value
    return value[: limit - 3] + "..."


def _tool_names_from_message(message: Dict[str, Any]) -> List[str]:
    tool_calls = message.get("tool_calls") if isinstance(message.get("tool_calls"), list) else []
    names: List[str] = []
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        function = call.get("function") if isinstance(call.get("function"), dict) else {}
        name = _safe_str(function.get("name"))
        if name:
            names.append(name)
    return names


def _summarize_tool_message(message: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "tool_name": _safe_str(message.get("name")),
        "content_excerpt": _truncate(message.get("content"), 500),
    }


def _serialize_tool_call_for_prompt(tool_call: Dict[str, Any]) -> Dict[str, Any]:
    function = tool_call.get("function") if isinstance(tool_call.get("function"), dict) else {}
    return {
        "name": _safe_str(function.get("name")),
        "arguments_excerpt": _truncate(function.get("arguments"), 300),
    }


def _serialize_message_for_prompt(message: Dict[str, Any]) -> Dict[str, Any]:
    serialized = {
        "role": _safe_str(message.get("role")),
        "name": _safe_str(message.get("name")),
        "content_excerpt": _truncate(message.get("content"), 500),
    }
    reasoning_excerpt = _truncate(message.get("reasoning_content"), 500)
    if reasoning_excerpt:
        serialized["reasoning_excerpt"] = reasoning_excerpt
    tool_calls = message.get("tool_calls") if isinstance(message.get("tool_calls"), list) else []
    if tool_calls:
        serialized["tool_calls"] = [
            _serialize_tool_call_for_prompt(tool_call)
            for tool_call in tool_calls
            if isinstance(tool_call, dict)
        ]
    tool_call_id = _safe_str(message.get("tool_call_id"))
    if tool_call_id:
        serialized["tool_call_id"] = tool_call_id
    return serialized


def _build_blocks(messages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    blocks: List[Dict[str, Any]] = []
    cursor = 0
    editable_index = 1

    while cursor < len(messages):
        message = deepcopy(messages[cursor])
        role = _safe_str(message.get("role"))
        block_messages: List[Dict[str, Any]] = [message]
        message_indices = [cursor]

        if role == "assistant" and isinstance(message.get("tool_calls"), list) and message.get("tool_calls"):
            next_cursor = cursor + 1
            while next_cursor < len(messages):
                next_message = messages[next_cursor]
                if _safe_str(next_message.get("role")) != "tool":
                    break
                block_messages.append(deepcopy(next_message))
                message_indices.append(next_cursor)
                next_cursor += 1
            cursor = next_cursor
            block_kind = "assistant_tool_turn"
        else:
            cursor += 1
            if role == "assistant":
                block_kind = "assistant_text"
            elif role == "tool":
                block_kind = "tool_orphan"
            else:
                block_kind = role or "unknown"

        tool_names: List[str] = []
        tool_summaries: List[Dict[str, Any]] = []
        assistant_content_excerpt = ""
        assistant_reasoning_excerpt = ""

        for block_message in block_messages:
            block_role = _safe_str(block_message.get("role"))
            if block_role == "assistant":
                assistant_content_excerpt = _truncate(block_message.get("content"), 320)
                assistant_reasoning_excerpt = _truncate(block_message.get("reasoning_content"), 420)
                for tool_name in _tool_names_from_message(block_message):
                    tool_names.append(tool_name)
            elif block_role == "tool":
                tool_summaries.append(_summarize_tool_message(block_message))
                if _safe_str(block_message.get("name")):
                    tool_names.append(_safe_str(block_message.get("name")))

        tool_names = [name for index, name in enumerate(tool_names) if name and name not in tool_names[:index]]

        if block_kind in {"system", "user"}:
            block_id = f"P{len(blocks) + 1:03d}"
        else:
            block_id = f"B{editable_index:03d}"
            editable_index += 1

        block = {
            "block_id": block_id,
            "kind": block_kind,
            "message_indices": message_indices,
            "messages": block_messages,
            "tool_names": tool_names,
            "assistant_content_excerpt": assistant_content_excerpt,
            "assistant_reasoning_excerpt": assistant_reasoning_excerpt,
            "tool_summaries": tool_summaries,
        }
        blocks.append(block)

    return blocks


def _split_blocks(blocks: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    prefix_count = 0
    for block in blocks:
        if block.get("kind") in {"system", "user"}:
            prefix_count += 1
        else:
            break
    prefix = list(blocks[:prefix_count])
    editable = list(blocks[prefix_count:])
    suffix: List[Dict[str, Any]] = []
    return prefix, editable, suffix


def _cleanup_refine_metadata(item: Dict[str, Any]) -> None:
    for stage_name in LEGACY_STAGES + [STAGE_HOLISTIC]:
        item.pop(_stage_field(stage_name), None)
    item.pop("trajectory_refine_notes", None)
    item.pop("trajectory_refine_history", None)
    item.pop("trajectory_refine_original_message_count", None)
    item.pop("trajectory_refine_current_message_count", None)


def _serialize_block_for_prompt(block: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "block_id": block.get("block_id"),
        "kind": block.get("kind"),
        "message_indices": block.get("message_indices", []),
        "tool_names": block.get("tool_names", []),
        "assistant_content_excerpt": block.get("assistant_content_excerpt", ""),
        "assistant_reasoning_excerpt": block.get("assistant_reasoning_excerpt", ""),
        "tool_summaries": block.get("tool_summaries", []),
        "message_views": [
            _serialize_message_for_prompt(message)
            for message in block.get("messages", [])
            if isinstance(message, dict)
        ],
    }


def _build_stage_input(item: Dict[str, Any], stage: str) -> Dict[str, Any]:
    messages = item.get("messages") if isinstance(item.get("messages"), list) else []
    blocks = _build_blocks(messages)
    prefix_blocks, editable_blocks, suffix_blocks = _split_blocks(blocks)
    user_message = ""
    for block in prefix_blocks:
        if block.get("kind") == "user":
            first_message = block.get("messages", [{}])[0] if block.get("messages") else {}
            user_message = _safe_str(first_message.get("content"))
            if user_message:
                break

    return {
        "item_key": _key(item),
        "stage": stage,
        "user_request_excerpt": _truncate(user_message, 600),
        "tool_names": [
            _safe_str(tool.get("function", {}).get("name"))
            for tool in item.get("tools", [])
            if isinstance(tool, dict)
            and isinstance(tool.get("function"), dict)
            and _safe_str(tool.get("function", {}).get("name"))
        ],
        "locked_prefix_blocks": [_serialize_block_for_prompt(block) for block in prefix_blocks],
        "editable_blocks": [_serialize_block_for_prompt(block) for block in editable_blocks],
        "locked_suffix_blocks": [_serialize_block_for_prompt(block) for block in suffix_blocks],
        "current_editable_order": [block.get("block_id") for block in editable_blocks],
        "selection_rules": [
            "Only reorder or delete whole editable blocks.",
            "Do not invent facts, tool calls, or tool results.",
            "Keep the shortest trajectory that still justifies the final outcome.",
            "Retain evidence needed for diagnosis, state refresh, adaptation, and final verification.",
            "Prefer grounded assistant conclusions over premature unsupported conclusions.",
        ],
    }


def _call_json_llm(system_prompt: str, payload: Dict[str, Any], model: str, llm_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    response = _llm_inference(
        provider="openai",
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": render_prompt_json(payload)},
            {"role": "user", "content": DEFAULT_USER_PROMPT},
        ],
        **llm_kwargs,
    )
    parsed = clean_json(response)
    if isinstance(parsed, dict):
        parsed.setdefault("raw_output", str(response or "").strip())
        return parsed
    return {"raw_output": str(response or "").strip()}


def _normalize_block_selection(raw_ids: Any, allowed_ids: Sequence[str], current_order: Sequence[str]) -> List[str]:
    if not isinstance(raw_ids, list):
        return list(current_order)
    allowed = set(allowed_ids)
    selected: List[str] = []
    seen = set()
    for raw_id in raw_ids:
        block_id = _safe_str(raw_id)
        if block_id in allowed and block_id not in seen:
            selected.append(block_id)
            seen.add(block_id)
    return selected or list(current_order)


def _rebuild_messages(prefix_blocks: Sequence[Dict[str, Any]], editable_map: Dict[str, Dict[str, Any]], ordered_ids: Sequence[str], suffix_blocks: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rebuilt: List[Dict[str, Any]] = []
    for block in prefix_blocks:
        rebuilt.extend(deepcopy(block.get("messages", [])))
    for block_id in ordered_ids:
        block = editable_map.get(block_id)
        if block:
            rebuilt.extend(deepcopy(block.get("messages", [])))
    for block in suffix_blocks:
        rebuilt.extend(deepcopy(block.get("messages", [])))
    return rebuilt


def _record_stage_history(
    item: Dict[str, Any],
    *,
    stage: str,
    before_order: Sequence[str],
    after_order: Sequence[str],
    notes: Sequence[str],
    raw_output: str,
    original_message_count: int,
    refined_message_count: int,
) -> None:
    history = item.setdefault("trajectory_refine_history", [])
    if not isinstance(history, list):
        history = []
        item["trajectory_refine_history"] = history
    history.append(
        {
            "stage": stage,
            "schema_version": SCRIPT_SCHEMA_VERSION,
            "before_editable_order": list(before_order),
            "after_editable_order": list(after_order),
            "dropped_block_ids": [block_id for block_id in before_order if block_id not in set(after_order)],
            "notes": [str(note).strip() for note in notes if str(note).strip()],
            "raw_output": raw_output,
            "original_message_count": original_message_count,
            "refined_message_count": refined_message_count,
        }
    )


def _apply_stage(item: Dict[str, Any], stage: str, model: str, llm_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    item_key = _key(item)
    print_item_event(f"Refine:{stage}", item_key, "start")

    messages = item.get("messages") if isinstance(item.get("messages"), list) else []
    blocks = _build_blocks(messages)
    prefix_blocks, editable_blocks, suffix_blocks = _split_blocks(blocks)
    editable_ids = [block.get("block_id") for block in editable_blocks]

    result = deepcopy(item)
    _cleanup_refine_metadata(result)
    result["trajectory_refine_source_signature"] = _source_signature(item)
    result["trajectory_refine_item_key"] = item_key

    if len(editable_blocks) <= 1:
        notes = ["Skipped stage because the trajectory has at most one editable block."]
        _record_stage_history(
            result,
            stage=stage,
            before_order=editable_ids,
            after_order=editable_ids,
            notes=notes,
            raw_output="",
            original_message_count=len(messages),
            refined_message_count=len(messages),
        )
        result[_stage_field(stage)] = SCRIPT_SCHEMA_VERSION
        print_item_event(f"Refine:{stage}", item_key, "skip", editable_blocks=len(editable_blocks))
        return result

    stage_input = _build_stage_input(result, stage)
    system_prompt = {
        STAGE_HOLISTIC: HOLISTIC_SYSTEM_PROMPT,
    }[stage]
    payload = _call_json_llm(system_prompt, stage_input, model, llm_kwargs)

    ordered_ids = _normalize_block_selection(payload.get("ordered_block_ids"), editable_ids, editable_ids)
    notes = payload.get("stage_notes") if isinstance(payload.get("stage_notes"), list) else []
    raw_output = _safe_str(payload.get("raw_output"))

    editable_map = {block.get("block_id"): block for block in editable_blocks}
    new_messages = _rebuild_messages(prefix_blocks, editable_map, ordered_ids, suffix_blocks)
    result["messages"] = new_messages
    result[_stage_field(stage)] = SCRIPT_SCHEMA_VERSION

    result.setdefault("trajectory_refine_notes", {})
    result["trajectory_refine_notes"][stage] = [str(note).strip() for note in notes if str(note).strip()]
    result["trajectory_refine_original_message_count"] = int(result.get("trajectory_refine_original_message_count", len(messages)) or len(messages))
    result["trajectory_refine_current_message_count"] = len(new_messages)

    _record_stage_history(
        result,
        stage=stage,
        before_order=editable_ids,
        after_order=ordered_ids,
        notes=notes,
        raw_output=raw_output,
        original_message_count=len(messages),
        refined_message_count=len(new_messages),
    )

    print_item_event(
        f"Refine:{stage}",
        item_key,
        "success",
        editable_before=len(editable_ids),
        editable_after=len(ordered_ids),
        messages_before=len(messages),
        messages_after=len(new_messages),
    )
    return result


def _run_stage(
    items: List[Dict[str, Any]],
    stage: str,
    model: str,
    save_file_path: str,
    max_workers: int,
    llm_kwargs: Dict[str, Any],
) -> List[Dict[str, Any]]:
    stage_name = f"TrajectoryRefine:{stage}"
    print_step_banner(stage_name, model=model, output=save_file_path, max_workers=max_workers)
    existing_items = _normalize_items(load_existing_items(save_file_path))
    result_map = build_completed_map(existing_items, _key, lambda item: _is_stage_done(item, stage))
    merged_result_map: Dict[str, Dict[str, Any]] = {item_key: deepcopy(item) for item_key, item in result_map.items()}

    for item in items:
        merged_result_map.setdefault(_key(item), deepcopy(item))

    remaining = [item for item in items if _key(item) not in result_map]

    print_step_resume(stage_name, len(items), len(items) - len(remaining))
    print_runtime_event(stage_name, "dispatch", remaining=len(remaining), max_workers=max_workers)

    if not remaining:
        results = build_ordered_results(items, merged_result_map, _key)
        checkpoint_json(results, save_file_path)
        print_step_done(stage_name, len(results), save_file_path, "items")
        return results

    new_since_save = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_apply_stage, item, stage, model, llm_kwargs): item for item in remaining}
        for future in tqdm(as_completed(futures), total=len(futures), desc=stage_name):
            item = futures[future]
            try:
                result = future.result()
                merged_result_map[_key(result)] = result
                new_since_save += 1
                if new_since_save >= SAVE_EVERY_N:
                    checkpoint_json(build_ordered_results(items, merged_result_map, _key), save_file_path)
                    print_step_checkpoint(stage_name, len(merged_result_map), "items")
                    new_since_save = 0
            except Exception as exc:
                print_item_event(stage_name, _key(item), "exception", error=str(exc))

    results = build_ordered_results(items, merged_result_map, _key)
    checkpoint_json(results, save_file_path)
    print_step_done(stage_name, len(results), save_file_path, "items")
    return results


def main(
    input_path: str,
    save_path: str,
    model: str,
    stage: str = STAGE_ALL,
    max_workers: int = 4,
    limit: Optional[int] = None,
    temperature: float = 0.0,
    **llm_kwargs: Any,
) -> List[Dict[str, Any]]:
    llm_kwargs = build_llm_request_kwargs(llm_kwargs, temperature)
    items = _normalize_items(read_json_file(input_path))
    if limit is not None:
        items = items[:limit]

    print_runtime_event("TrajectoryRefine", "loaded", items=len(items), input=input_path, stage=stage)
    if stage == STAGE_ALL:
        results = items
        for current_stage in STAGE_ORDER:
            results = _run_stage(results, current_stage, model, save_path, max_workers, llm_kwargs)
        return results

    if stage not in STAGE_ORDER:
        raise ValueError(f"Unsupported stage: {stage}")
    return _run_stage(items, stage, model, save_path, max_workers, llm_kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Refine final_train_data trajectories with one constrained holistic LLM pass")
    parser.add_argument("--input-path", default="benchmark/final_train_data.json")
    parser.add_argument("--save-path", default="benchmark/final_train_data_refined.json")
    parser.add_argument("--model", default="minimax2.5")
    parser.add_argument("--stage", choices=[STAGE_HOLISTIC, STAGE_ALL], default=STAGE_ALL)
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    add_temperature_arg(parser, default=0.7)
    args = parser.parse_args()
    main(
        input_path=args.input_path,
        save_path=args.save_path,
        model=args.model,
        stage=args.stage,
        max_workers=args.max_workers,
        limit=args.limit,
        temperature=args.temperature,
    )