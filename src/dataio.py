"""JSON-Lines reading/writing for calls (one call per line)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator

from .schema import Call


def write_jsonl(calls: Iterable[Call], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for c in calls:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def iter_jsonl(path: str | Path) -> Iterator[Call]:
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield Call.from_dict(json.loads(line))


def read_jsonl(path: str | Path) -> list[Call]:
    return list(iter_jsonl(path))
