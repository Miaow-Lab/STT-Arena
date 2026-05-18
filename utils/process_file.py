"""File I/O helpers with support for a few non-JSON-native Python types."""

from __future__ import annotations

import datetime
import decimal
import json
import os

import jsonpickle


class UnsupportedType(Exception):
    pass


def convert_for_save(obj):
    if isinstance(obj, set):
        return {"__type__": "set", "items": [convert_for_save(item) for item in obj]}
    if isinstance(obj, tuple):
        return {"__type__": "tuple", "items": [convert_for_save(item) for item in obj]}
    if isinstance(obj, datetime.datetime):
        return {"__type__": "datetime", "value": obj.isoformat()}
    if isinstance(obj, decimal.Decimal):
        return {"__type__": "decimal", "value": str(obj)}
    if isinstance(obj, dict):
        allowed_key_types = (str, int, float, bool, type(None))
        if all(isinstance(key, allowed_key_types) for key in obj.keys()):
            return {key: convert_for_save(value) for key, value in obj.items()}

        items = []
        for key, value in obj.items():
            converted_key = key
            if not isinstance(key, allowed_key_types):
                converted_key = {"__type__": "key", "value": convert_for_save(key)}
            items.append((converted_key, convert_for_save(value)))
        return {"__type__": "dict", "items": items}
    if isinstance(obj, list):
        return [convert_for_save(item) for item in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    raise UnsupportedType(f"Unsupported type: {type(obj).__name__}")


def restore_after_load(obj):
    if isinstance(obj, dict) and "__type__" in obj:
        obj_type = obj["__type__"]
        if obj_type == "set":
            return set(restore_after_load(item) for item in obj["items"])
        if obj_type == "tuple":
            return tuple(restore_after_load(item) for item in obj["items"])
        if obj_type == "datetime":
            return datetime.datetime.fromisoformat(obj["value"])
        if obj_type == "decimal":
            return decimal.Decimal(obj["value"])
        if obj_type == "key":
            return restore_after_load(obj["value"])
        if obj_type == "dict":
            restored = {}
            for key, value in obj["items"]:
                if isinstance(key, dict) and key.get("__type__") == "key":
                    key = restore_after_load(key["value"])
                restored[key] = restore_after_load(value)
            return restored
        return obj
    if isinstance(obj, dict):
        return {key: restore_after_load(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [restore_after_load(item) for item in obj]
    return obj


def save_file(file_path, data):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    if file_path.endswith(".json"):
        try:
            with open(file_path, "w", encoding="utf-8") as handle:
                json.dump(convert_for_save(data), handle, indent=2, ensure_ascii=False)
            return
        except UnsupportedType as exc:
            print(f"[Save Warning] {exc}, falling back to jsonpickle")
            with open(file_path, "w", encoding="utf-8") as handle:
                handle.write(jsonpickle.encode(data, indent=2))
            return
    if file_path.endswith(".txt"):
        with open(file_path, "w", encoding="utf-8") as handle:
            handle.write(data)
        return
    raise ValueError(f"Unsupported file type: {file_path}")


def read_file(file_path):
    if file_path.endswith(".json"):
        with open(file_path, "r", encoding="utf-8") as handle:
            content = handle.read()
        if any(tag in content for tag in ('"py/object"', '"py/tuple"', '"py/set"')):
            return jsonpickle.decode(content)
        return restore_after_load(json.loads(content))
    if file_path.endswith(".txt"):
        with open(file_path, "r", encoding="utf-8") as handle:
            return handle.read()
    raise ValueError(f"Unsupported file type: {file_path}")
