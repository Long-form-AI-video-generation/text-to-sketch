"""Synthetic native token builds for reader tests."""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from pathlib import Path

import numpy as np


Sample = tuple[str, list[int]]


def activate_token_build(root: Path, build_id: str) -> None:
    active = root / "meta.npz"
    if active.is_file():
        with np.load(active) as metadata:
            old = str(metadata["build_id"])
        (root / "versions" / old / ".pending_activation").unlink(missing_ok=True)
    swap = root / ".meta_swap.npz"
    shutil.copyfile(root / "versions" / build_id / "meta.npz", swap)
    swap.replace(active)


def write_token_build(
    root: Path,
    build_id: str,
    *,
    train: Sequence[Sample] = (),
    valid: Sequence[Sample] = (),
    test: Sequence[Sample] = (),
    manifest: Path | None = None,
    dictionary_fingerprint: str | None = None,
    token_layout: dict[str, int] | None = None,
    activate: bool = True,
) -> Path:
    version = root / "versions" / build_id
    version.mkdir(parents=True)
    report = version / "preparation_report.json"
    report.write_text(json.dumps({
        "build_id": build_id,
        "manifest_path": str(manifest) if manifest is not None else None,
    }), encoding="utf-8")
    metadata = {
        "schema_version": 3, "build_id": build_id, "format": "tok_dict",
        "is_published": True, "report_file": report.relative_to(root).as_posix(),
    }
    if dictionary_fingerprint is not None:
        metadata["dictionary_fingerprint"] = dictionary_fingerprint
    if token_layout is not None:
        metadata.update(token_layout)
    for split, samples in (("train", train), ("valid", valid), ("test", test)):
        chunk = version / ("train_000.npz" if split == "train" else f"{split}.npz")
        ids = [sample_id for sample_id, _ in samples]
        sequences = np.empty(len(samples), dtype=object)
        sequences[:] = [np.asarray(tokens, dtype=np.int64) for _, tokens in samples]
        np.savez(chunk, x=sequences, y=np.zeros(len(samples), dtype=np.int64), sample_ids=ids)
        metadata[f"{split}_chunks"] = [chunk.relative_to(root).as_posix()]
        metadata[f"{split}_chunk_counts"] = [len(samples)]
        metadata[f"{split}_sample_ids"] = ids
        metadata[f"n_samples_{split}"] = len(samples)
    np.savez(version / "meta.npz", **metadata)
    (version / ".pending_activation").touch()
    if activate:
        activate_token_build(root, build_id)
    return version
