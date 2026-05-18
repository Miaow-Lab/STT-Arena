"""Simple JSON file helpers shared by evaluation utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_json_file(path: str) -> Any:
    file_path = Path(path)
    return json.loads(file_path.read_text(encoding="utf-8"))


def write_json_file(path: str, data: Any) -> None:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
