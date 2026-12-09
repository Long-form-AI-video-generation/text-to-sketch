"""Pinned metadata and validated chunk traversal for Sketchformer datasets."""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np


_SPLITS = ("train", "valid", "test")
TOKEN_FORMATS = frozenset({"tok_dict", "token", "tokens"})
# Schema 2 exposed these flat files before swapping the active metadata.
_OLD_VERSIONED_CHUNK = re.compile(r"(?:train_[0-9]+|valid|test)_.+\.npz")


def _read_metadata(path: Path) -> dict[str, Any]:
    try:
        with np.load(path, allow_pickle=True) as archive:
            metadata = {}
            for key in archive.files:
                value = archive[key]
                metadata[key] = value.item() if value.shape == () else value
            return metadata
    except FileNotFoundError:
        return {}


def _file_identity(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_dev, stat.st_ino


class DatasetSnapshot:
    """Read one registry and keep its paths independent of later publications."""

    def __init__(self, root: str | Path, metadata_file: str = "meta.npz") -> None:
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"Dataset root does not exist: {self.root}")
        self.metadata_path = (self.root / metadata_file).resolve()
        if not self.metadata_path.is_relative_to(self.root):
            raise ValueError(f"Metadata path is outside the dataset root: {self.metadata_path}")

        active_path = self.root / "meta.npz"
        archive_identity = (
            _file_identity(self.metadata_path)
            if self.metadata_path.parent.parent == self.root / "versions" else None
        )
        self.metadata = _read_metadata(self.metadata_path)
        self.token_format = str(self.metadata.get("format", "")) in TOKEN_FORMATS
        self.published = bool(self.metadata.get("is_published", False))
        self.report_path: Path | None = None
        self._chunks: dict[str, list[Path]] = {}

        if not self.metadata and (
            self.metadata_path != active_path or (self.root / "versions").is_dir()
        ):
            raise self.unpublished(f"Missing metadata file {self.metadata_path}.")
        if not self.published and (
            self.token_format
            or {"is_published", "build_id", "preparation_id"}.intersection(self.metadata)
        ):
            raise self.unpublished("Metadata is missing the verified publication marker.")

        version = None
        registry_base = Path()
        if self.token_format or "build_id" in self.metadata:
            build_id = self.metadata.get("build_id", "")
            if (
                not self.token_format
                or self.metadata.get("schema_version") != 3
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", str(build_id))
            ):
                raise ValueError(
                    f"Unsupported tok-dict dataset metadata at {self.metadata_path}; "
                    "rebuild the dataset at a fresh path."
                )
            version = Path("versions") / str(build_id)
            if self.metadata_path != active_path:
                if self.metadata_path != self.root / version / "meta.npz":
                    raise ValueError(f"Metadata path does not match build {build_id}: {self.metadata_path}")
                pending = self.root / version / ".pending_activation"
                archive = self.metadata
                if pending.exists():
                    active = _read_metadata(active_path)
                    if (
                        active.get("schema_version") == 3
                        and active.get("format") in TOKEN_FORMATS
                        and active.get("is_published")
                        and active.get("build_id") == build_id
                    ):
                        self.metadata = active
                    elif pending.exists():
                        raise self.unpublished(f"Build {build_id} has not been activated.")
                if (
                    self.metadata is archive and archive_identity is not None
                    and _file_identity(self.metadata_path) != archive_identity
                ):
                    raise self.unpublished(f"Build {build_id} changed while opening its archive.")
            report = self._required("report_file")
            self.report_path = self._registry_path(report, version)
            if not self.report_path.is_file():
                raise FileNotFoundError(f"Published preparation report does not exist: {self.report_path}")
        elif "preparation_id" in self.metadata:
            preparation_id = str(self.metadata["preparation_id"])
            version = Path("versions") / preparation_id
            publication_root = None
            if self.root.parent.name == "versions" and self.root.name == preparation_id:
                publication_root = self.root.parent.parent
                version = Path()
            elif self.metadata_path == self.root / version / "meta.npz":
                publication_root = self.root
                registry_base = version
            if publication_root is not None:
                # A version-local registry can exist before its first activation.
                # The producer retains the former active pointer before switching.
                active = _read_metadata(publication_root / "meta.npz")
                if active.get("preparation_id") != preparation_id or not active.get("is_published"):
                    archived = _read_metadata(
                        publication_root / "versions" / f"{preparation_id}_meta.npz"
                    )
                    if archived.get("preparation_id") != preparation_id or not archived.get("is_published"):
                        raise self.unpublished(f"Version {preparation_id} has not been activated.")

        seen: set[Path] = set()
        for split in _SPLITS:
            key = f"{split}_chunks"
            if self.published:
                names = self._required(key)
                counts = self._required(f"{split}_chunk_counts")
                total = int(self._required(f"n_samples_{split}"))
                if (
                    not isinstance(names, np.ndarray) or names.ndim != 1 or not len(names)
                    or not isinstance(counts, np.ndarray) or counts.shape != names.shape
                    or np.any(counts < 0) or sum(map(int, counts)) != total
                ):
                    raise ValueError(f"Invalid chunk registry for published split '{split}' in {self.metadata_path}")
                if self.token_format:
                    ids = self._required(f"{split}_sample_ids")
                    if not isinstance(ids, np.ndarray) or ids.shape != (total,):
                        raise ValueError(f"Invalid sample ID registry for split '{split}' in {self.metadata_path}")
            elif key in self.metadata:
                names = self.metadata[key]
            else:
                continue

            files = self._chunks[split] = []
            for name in names:
                relative = Path(str(name))
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(f"Invalid registered path {name!r} in {self.metadata_path}")
                file_path = self._registry_path(registry_base / relative, version)
                resolved = file_path.resolve()
                if resolved in seen:
                    raise ValueError(f"Duplicate registered chunk: {file_path}")
                seen.add(resolved)
                files.append(file_path)

    def unpublished(self, reason: str) -> RuntimeError:
        return RuntimeError(f"Dataset at {self.root} is not published or build was interrupted. {reason}")

    def _required(self, key: str) -> Any:
        if key not in self.metadata:
            raise ValueError(f"Missing {key} in published metadata: {self.metadata_path}")
        return self.metadata[key]

    def _registry_path(self, name: Any, version: Path | None) -> Path:
        relative = Path(str(name))
        file_path = self.root / relative
        if (
            relative.is_absolute() or ".." in relative.parts
            or not file_path.resolve().is_relative_to(self.root / (version or Path()))
            or (version is not None and not relative.is_relative_to(version))
            or (version is None and not self._is_legacy_file(file_path))
        ):
            raise ValueError(f"Invalid registered path {name!r} in {self.metadata_path}")
        return file_path

    def _is_legacy_file(self, path: Path) -> bool:
        resolved = path.resolve()
        return (
            path.parent == self.root and resolved.parent == self.root
            and not path.name.startswith(".") and not resolved.name.startswith(".")
            and not _OLD_VERSIONED_CHUNK.fullmatch(path.name)
            and not _OLD_VERSIONED_CHUNK.fullmatch(resolved.name)
        )

    def resolve_files(
        self, split: str, *, train_pattern: str = "train_*.npz",
        valid_file: str = "valid.npz", test_file: str = "test.npz",
    ) -> list[Path]:
        if split not in _SPLITS:
            raise ValueError("split must be one of: train, valid, test")
        if split in self._chunks:
            files = self._chunks[split]
        else:
            candidates = (
                sorted(self.root.glob(train_pattern)) if split == "train"
                else [self.root / (valid_file if split == "valid" else test_file)]
            )
            files = [path for path in candidates if self._is_legacy_file(path)]
        if not files:
            raise FileNotFoundError(f"No {split} files found under {self.root}")
        for path in files:
            if not path.is_file():
                raise FileNotFoundError(f"Required chunk file does not exist: {path}")
        return files

    def iter_chunks(
        self, split: str, files: Sequence[Path], *, require_labels: bool = False,
    ) -> Iterator[tuple[Path, np.ndarray, np.ndarray | None]]:
        """Yield sequences and IDs, checking the same invariants for training and eval."""
        counts = self.metadata.get(f"{split}_chunk_counts")
        total = self.metadata.get(f"n_samples_{split}")
        expected_ids = self.metadata.get(f"{split}_sample_ids")
        if counts is not None and len(files) != len(counts):
            raise ValueError(f"Chunk list length mismatch for split {split}")
        offset = 0
        for chunk_index, path in enumerate(files):
            with np.load(path, allow_pickle=True) as chunk:
                if "x" not in chunk:
                    raise ValueError(f"Missing x array in {path}")
                sequences = chunk["x"]
                count = len(sequences)
                if require_labels or self.published:
                    if "y" not in chunk:
                        raise ValueError(f"Missing y array in {path}")
                    if count != len(chunk["y"]):
                        raise ValueError(f"Mismatched x/y lengths in {path}")
                ids = chunk["sample_ids"] if "sample_ids" in chunk else None
            if counts is not None and count != int(counts[chunk_index]):
                raise ValueError(f"Chunk count mismatch in {path}: expected {counts[chunk_index]}, got {count}")
            if ids is not None and len(ids) != count:
                raise ValueError(f"Sample ID count mismatch in {path}")
            if expected_ids is not None:
                if ids is None:
                    raise ValueError(f"Missing sample_ids in published chunk {path}")
                expected = expected_ids[offset:offset + count]
                if len(expected) != count or any(str(a) != str(b) for a, b in zip(ids, expected)):
                    raise ValueError(f"Sample IDs mismatch for split '{split}' in {path}")
            offset += count
            yield path, sequences, ids
        if total is not None and offset != int(total):
            raise ValueError(f"Total sample count mismatch for split '{split}': expected {total}, got {offset}")
        if expected_ids is not None and offset != len(expected_ids):
            raise ValueError(f"Sample IDs mismatch for split '{split}' in {self.metadata_path}")
        if not offset and self.published:
            raise ValueError(f"Split {split} is empty under {self.root}")
