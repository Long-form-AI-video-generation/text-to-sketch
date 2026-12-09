"""PyTorch dataset for Sketchformer-ready stroke3 or tok-dict chunks."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from torch.utils.data import Dataset

from dataloaders.dataset_snapshot import DatasetSnapshot, TOKEN_FORMATS


@dataclass(frozen=True)
class StrokeSampleIndex:
    """Location metadata for one sketch inside a chunk file."""

    file_path: Path
    local_index: int
    length: int
    sample_id: str


class StrokeSequenceDataset(Dataset):
    """Load sketch sequences saved as ``x`` and ``y`` arrays in ``.npz`` chunks."""

    def __init__(
        self,
        root: str | Path | DatasetSnapshot,
        *,
        split: str,
        train_pattern: str = "train_*.npz",
        valid_file: str = "valid.npz",
        test_file: str = "test.npz",
        metadata_file: str = "meta.npz",
        format_type: str = "stroke3",
        transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        max_cached_files: int = 2,
    ) -> None:
        snapshot = root if isinstance(root, DatasetSnapshot) else DatasetSnapshot(root, metadata_file)
        self.root = snapshot.root
        self.split = split
        self.format_type = format_type
        self.transform = transform
        self.max_cached_files = max(0, int(max_cached_files))
        self._cache: OrderedDict[Path, dict[str, np.ndarray]] = OrderedDict()

        self.metadata = snapshot.metadata
        if format_type in TOKEN_FORMATS and not snapshot.token_format:
            if not snapshot.metadata:
                raise snapshot.unpublished(f"Missing metadata file {snapshot.metadata_path}.")
            raise ValueError(
                f"Expected a published tok-dict dataset at {self.root}; "
                "rebuild the dataset at a fresh path."
            )
        self.files = snapshot.resolve_files(
            split, train_pattern=train_pattern, valid_file=valid_file, test_file=test_file,
        )
        self.index = self._build_index(snapshot)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, item: int) -> dict[str, Any]:
        entry = self.index[item]
        data = self._load_chunk(entry.file_path)
        sequence = data["x"][entry.local_index]
        label = int(np.asarray(data["y"][entry.local_index]).reshape(-1)[0])

        sample: dict[str, Any] = {
            "label": label,
            "length": int(len(sequence)),
            "source_file": str(entry.file_path),
            "source_index": int(entry.local_index),
            "sample_id": entry.sample_id,
        }
        if self.format_type in TOKEN_FORMATS:
            sample["tokens"] = np.asarray(sequence, dtype=np.int64)
        elif self.format_type == "stroke3":
            sample["stroke3"] = np.asarray(sequence, dtype=np.float32)
        else:
            raise ValueError("format_type must be one of: stroke3, tok_dict")
        if self.transform is not None:
            sample = self.transform(sample)
        return sample

    @property
    def lengths(self) -> list[int]:
        return [entry.length for entry in self.index]

    def _build_index(self, snapshot: DatasetSnapshot) -> list[StrokeSampleIndex]:
        index: list[StrokeSampleIndex] = []
        for file_path, sequences, sample_ids in snapshot.iter_chunks(
            self.split, self.files, require_labels=True,
        ):
            for local_index, stroke in enumerate(sequences):
                sample_id = (
                    str(sample_ids[local_index])
                    if sample_ids is not None
                    else f"{file_path.stem}:{local_index}"
                )
                index.append(
                    StrokeSampleIndex(
                        file_path=file_path,
                        local_index=local_index,
                        length=int(len(stroke)),
                        sample_id=sample_id,
                    )
                )
        if not index:
            raise ValueError(f"Split {self.split} is empty under {self.root}")
        return index

    def _load_chunk(self, file_path: Path) -> dict[str, np.ndarray]:
        if self.max_cached_files == 0:
            return self._read_npz(file_path)

        cached = self._cache.get(file_path)
        if cached is not None:
            self._cache.move_to_end(file_path)
            return cached

        loaded = self._read_npz(file_path)
        self._cache[file_path] = loaded
        while len(self._cache) > self.max_cached_files:
            self._cache.popitem(last=False)
        return loaded

    @staticmethod
    def _read_npz(file_path: Path) -> dict[str, np.ndarray]:
        with np.load(file_path, allow_pickle=True) as data:
            return {key: data[key] for key in ("x", "y")}
