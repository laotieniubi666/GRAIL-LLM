from __future__ import annotations

import json
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Type, TypeVar

T = TypeVar("T")


def read_jsonl(path: str | Path) -> Iterator[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}: {exc}") from exc


def write_jsonl(path: str | Path, records: Iterable[Any]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            if is_dataclass(record):
                record = record.__dict__
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def load_dataclasses(path: str | Path, cls: Type[T]) -> List[T]:
    allowed = {f.name for f in fields(cls)}
    result: List[T] = []
    for row in read_jsonl(path):
        result.append(cls(**{key: value for key, value in row.items() if key in allowed}))
    return result


def dump_json(path: str | Path, payload: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
