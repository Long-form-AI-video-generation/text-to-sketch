"""Read preprocessing manifests stored as JSON arrays or JSON Lines."""

from __future__ import annotations

import json
from collections.abc import Iterator
from itertools import chain
from pathlib import Path
from typing import Any


def iter_manifest_records(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield the one-based item or line number and each manifest record."""
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            first = line.lstrip()
            if first:
                break
        else:
            return

        if first.startswith("["):
            try:
                records = json.loads(first + handle.read())
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON array in preprocessing manifest {path}") from exc
            for item_number, record in enumerate(records, start=1):
                if not isinstance(record, dict):
                    raise ValueError(f"Expected an object in preprocessing manifest {path}, item {item_number}")
                yield item_number, record
            return

        for line_number, line in enumerate(chain((first,), handle), start=line_number):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in preprocessing manifest {path}:{line_number}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected an object in preprocessing manifest {path}:{line_number}")
            yield line_number, record
