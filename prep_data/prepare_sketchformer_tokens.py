"""Prepare tok-dict chunks for native Sketchformer fine-tuning."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import stat
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from prep_data.prepare_sketchformer import build_splits, chunk_sketch_data
from prep_data.sketch_token.create_token_dict import load_codebook_with_fingerprint
from utils.io import load_token_sequence, load_token_sequence_with_metadata
from utils.paths import DEFAULT_SKETCH_TOKEN_DIR, DEFAULT_STROKE5_DIR, PROCESSED_DATA_DIR
from utils.preprocessing_manifest import iter_manifest_records
from utils.tokenizer import encode_stroke5


_MANIFEST_SCHEMA_VERSION = 3
_DATASET_SCHEMA_VERSION = 3
_PENDING_ACTIVATION = ".pending_activation"


def load_stroke5_file(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        if len(data.files) != 1:
            raise ValueError(f"Expected one array in {path}, found {data.files}")
        values = data[data.files[0]]
    if values.ndim != 2 or values.shape[1] != 5 or values.dtype.kind not in "iuf":
        raise ValueError(f"Expected a numeric (n, 5) Stroke5 array in {path}")
    return values.astype(np.float32, copy=False)


def load_token_file(path: Path) -> np.ndarray:
    return load_token_sequence(path)


def truncate_tokens(
    tokens: np.ndarray,
    *,
    max_length: int | None,
    sep_token_id: int,
    eos_token_id: int,
) -> np.ndarray:
    sequence = np.asarray(tokens, dtype=np.int64)
    if max_length is None or len(sequence) <= max_length:
        return sequence
    if max_length <= 0:
        raise ValueError("--max-length must be positive")

    truncated = np.array(sequence[:max_length], copy=True, dtype=np.int64)
    if max_length == 1:
        truncated[-1] = int(eos_token_id)
    else:
        truncated[-2:] = [int(sep_token_id), int(eos_token_id)]
    return truncated


def save_chunk(
    path: Path,
    token_sequences: list[np.ndarray],
    labels: list[int],
    sample_ids: list[str] | None = None,
) -> None:
    payload = {
        "x": np.asarray(token_sequences, dtype=object),
        "y": np.asarray(labels, dtype=np.int32),
        "token_lengths": np.asarray([len(tokens) for tokens in token_sequences], dtype=np.int32),
    }
    if sample_ids is not None:
        payload["sample_ids"] = np.asarray(sample_ids, dtype=object)
    np.savez_compressed(
        path,
        **payload,
    )


def _validate_build_id(build_id: Any) -> str:
    if not isinstance(build_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", build_id):
        raise ValueError(
            f"Invalid build ID {build_id!r}: expected a letter or digit followed by letters, digits, '.', '_' or '-'"
        )
    return build_id


def _active_build_id(active_meta: Path) -> str | None:
    if not active_meta.exists() and not active_meta.is_symlink():
        return None
    if active_meta.is_symlink() or not active_meta.is_file():
        raise ValueError(f"Invalid dataset metadata path {active_meta}; rebuild at a fresh --target-dir")
    with np.load(active_meta, allow_pickle=False) as previous:
        if (
            "schema_version" not in previous.files
            or previous["schema_version"].item() != _DATASET_SCHEMA_VERSION
            or "is_published" not in previous.files
            or previous["is_published"].item() is not True
            or "format" not in previous.files
            or previous["format"].item() != "tok_dict"
            or "build_id" not in previous.files
        ):
            raise ValueError(
                f"Cannot replace legacy or unpublished dataset {active_meta}; "
                "rebuild it at a fresh --target-dir"
            )
        return _validate_build_id(previous["build_id"].item())


@contextmanager
def _stage_publication(target_path: Path, build_id: str) -> Iterator[Path]:
    active_meta = target_path / "meta.npz"
    versions_dir = target_path / "versions"
    version_dir = versions_dir / build_id
    # Lock the directory inode; interrupted publishers cannot leave a stale lock.
    lock = os.open(target_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous_id = _active_build_id(active_meta)
        if previous_id == build_id:
            raise ValueError(f"Build ID {build_id} is already published; use a new build ID")
        if versions_dir.is_symlink():
            raise FileExistsError(f"Refusing to publish into a symlink: {versions_dir}")
        if previous_id is not None:
            previous_dir = versions_dir / previous_id
            if previous_dir.is_symlink() or not (previous_dir / "meta.npz").is_file():
                raise ValueError(f"Active build {previous_id} has no archived metadata in {previous_dir}")
            # While it was active, root metadata proved this version had committed.
            # Clear the marker before switching so its archive remains readable.
            (previous_dir / _PENDING_ACTIVATION).unlink(missing_ok=True)
        else:
            legacy_file = next(target_path.glob("train_*.npz"), None)
            if legacy_file is None:
                for name in ("valid.npz", "test.npz", "preparation_report.json"):
                    path = target_path / name
                    if path.exists() or path.is_symlink():
                        legacy_file = path
                        break
            if legacy_file is not None:
                raise FileExistsError(
                    f"Unpublished output exists: {legacy_file}; rebuild at a fresh --target-dir"
                )
        versions_dir.mkdir(exist_ok=True)
        if version_dir.exists() or version_dir.is_symlink():
            if version_dir.is_symlink() or not (version_dir / _PENDING_ACTIVATION).is_file():
                raise ValueError(f"Build ID {build_id} is already published or reserved at {version_dir}")
            # A publisher was interrupted after moving its complete version, but
            # before activation. It was never active and may be replaced.
            shutil.rmtree(version_dir)

        with tempfile.TemporaryDirectory(prefix=".staging_", dir=target_path) as staging:
            staging_path = Path(staging)
            staged_version = staging_path / "version"
            staged_version.mkdir()
            yield staged_version

            candidate_meta = staging_path / "meta.npz"
            shutil.copyfile(staged_version / "meta.npz", candidate_meta)
            (staged_version / _PENDING_ACTIVATION).touch()
            try:
                os.rename(staged_version, version_dir)
                os.replace(candidate_meta, active_meta)
            finally:
                # If activation consumed the candidate, the version is committed
                # and must not be removed even if the caller was interrupted.
                if not staged_version.exists() and candidate_meta.exists():
                    shutil.rmtree(version_dir)
    finally:
        os.close(lock)


def _sample_id(record: dict[str, Any]) -> str | None:
    value = record.get("sample_id") or record.get("drawing_id") or record.get("id")
    return str(value) if value is not None else None


def discover_manifest(source_path: Path, manifest_arg: str | Path | None = None) -> Path | None:
    if manifest_arg:
        p = Path(manifest_arg)
        if not p.is_file():
            raise FileNotFoundError(f"Specified manifest file not found: {p}")
        return p
    candidates = [
        source_path / "preprocessing_manifest.jsonl",
        source_path.parent / "preprocessing_manifest.jsonl",
        source_path / "preprocessing_manifest.json",
        source_path.parent / "preprocessing_manifest.json",
        source_path / "manifest.jsonl",
        source_path.parent / "manifest.jsonl",
        source_path / "manifest.json",
        source_path.parent / "manifest.json",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def load_manifest_records(manifest_path: Path) -> list[dict[str, Any]]:
    records = [record for _, record in iter_manifest_records(manifest_path)]
    seen_ids: set[str] = set()
    duplicate_ids: list[str] = []
    for r in records:
        sid = _sample_id(r)
        if sid is not None:
            if sid in seen_ids:
                duplicate_ids.append(sid)
            seen_ids.add(sid)
    if duplicate_ids:
        raise ValueError(f"Duplicate drawing IDs detected in manifest: {sorted(set(duplicate_ids))}")

    return records


def _resolve_sample_file(
    source_path: Path, sample_id: str, record: dict[str, Any], *, token_mode: bool,
) -> Path:
    key = "tokens_path" if token_mode else "stroke5_path"
    declared = record.get(key)
    versioned = record.get("schema_version") == _MANIFEST_SCHEMA_VERSION
    if declared is None:
        if versioned:
            raise ValueError(f"Accepted versioned sample '{sample_id}' is missing {key}")
        path = source_path / f"{sample_id}.npz"
    else:
        if not isinstance(declared, str) or not declared.strip():
            raise ValueError(f"Invalid {key} for accepted sample '{sample_id}': {declared!r}")
        path = Path(declared)
        if versioned and not path.is_absolute():
            raise ValueError(f"Versioned {key} for accepted sample '{sample_id}' must be absolute")
        path = source_path / path
    resolved = path.resolve()
    if not resolved.is_relative_to(source_path):
        raise ValueError(
            f"{key} for accepted sample '{sample_id}' resolves outside input root {source_path}: {path}"
        )
    return resolved


def _manifest_inputs(
    manifest_path: Path, source_path: Path, *, token_mode: bool, build_id: str | None,
) -> tuple[list[tuple[Path, str, dict[str, Any]]], str | None]:
    records = load_manifest_records(manifest_path)
    accepted: list[tuple[str, dict[str, Any]]] = []
    accepted_build_ids: set[str] = set()
    for record in records:
        versioned = "schema_version" in record
        if versioned and record["schema_version"] != _MANIFEST_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported preprocessing manifest schema {record['schema_version']!r} in "
                f"{manifest_path}; rerun preprocessing at a fresh output path"
            )
        status = record.get("status")
        if status != "accepted" and not (status is None and not versioned and record.get("accepted") is True):
            continue
        sid = _sample_id(record)
        if sid is None or not sid.strip():
            raise ValueError("Accepted manifest record is missing sample_id")
        if versioned:
            required = ("sample_id", "build_id", "token_dictionary_sha256")
            if token_mode:
                required += ("tokens_sha256",)
            for key in required:
                value = record.get(key)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"Accepted versioned sample '{sid}' requires a nonempty {key}")
        recorded_id = record.get("build_id")
        if recorded_id is not None:
            accepted_build_ids.add(_validate_build_id(recorded_id))
        accepted.append((sid, record))

    if len(accepted_build_ids) > 1:
        raise ValueError(
            "Multiple distinct build IDs detected among accepted records in manifest: "
            f"{sorted(accepted_build_ids)}. All accepted records must share a single consistent build_id."
        )
    manifest_build_id = next(iter(accepted_build_ids), None)
    if manifest_build_id is not None:
        if any(record.get("build_id") is None for _, record in accepted):
            raise ValueError("Accepted records mix identified and unidentified build IDs")
        if build_id is not None and build_id != manifest_build_id:
            raise ValueError(
                f"Build ID mismatch for accepted sample '{accepted[0][0]}': "
                f"manifest recorded '{manifest_build_id}', expected '{build_id}'"
            )
    if len({"schema_version" in record for _, record in accepted}) > 1:
        raise ValueError("Accepted records mix versioned and unversioned manifest schemas")

    items: list[tuple[Path, str, dict[str, Any]]] = []
    selected_files: dict[tuple[int, int], str] = {}
    for sid, record in accepted:
        path = _resolve_sample_file(source_path, sid, record, token_mode=token_mode)
        try:
            file_info = path.stat()
        except FileNotFoundError:
            file_info = None
        if file_info is None or not stat.S_ISREG(file_info.st_mode):
            raise FileNotFoundError(
                f"Missing {'token' if token_mode else 'stroke5'} file for accepted sample '{sid}': {path}"
            )
        identity = (file_info.st_dev, file_info.st_ino)
        if identity in selected_files:
            raise ValueError(
                f"Accepted samples '{selected_files[identity]}' and '{sid}' resolve to the same artifact: {path}"
            )
        selected_files[identity] = sid
        items.append((path, sid, record))
    return items, manifest_build_id


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare anime stroke5 data as tok-dict Sketchformer chunks."
    )
    parser.add_argument("--source-dir", default=DEFAULT_STROKE5_DIR)
    parser.add_argument(
        "--tokens-dir",
        default=None,
        help="Use pre-encoded token .npz files instead of re-encoding stroke5.",
    )
    parser.add_argument(
        "--token-dict-dir",
        default=DEFAULT_SKETCH_TOKEN_DIR,
        help="Directory containing codebook.npy and metadata.json.",
    )
    parser.add_argument(
        "--target-dir",
        default=PROCESSED_DATA_DIR / "sketchformer-ready-data" / "tok-dict",
    )
    parser.add_argument("--n-chunks", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-frac", type=float, default=0.8)
    parser.add_argument("--valid-frac", type=float, default=0.1)
    parser.add_argument("--test-frac", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument(
        "--overlength-policy",
        choices=("error", "reject", "truncate"),
        default=None,
        help=(
            "error/reject preserve complete sketches. Defaults to error for "
            "--tokens-dir and truncate for legacy stroke5 input."
        ),
    )
    parser.add_argument(
        "--error-feedback",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use cumulative-error-correcting quantization for stroke5 input.",
    )
    parser.add_argument("--n-classes", type=int, default=1)
    parser.add_argument(
        "--manifest",
        default=None,
        help="Preprocessing manifest; unversioned relative artifact paths are relative to the input directory.",
    )
    parser.add_argument(
        "--build-id",
        default=None,
        help="Build ID for dataset lineage tracking and verification.",
    )
    parser.add_argument(
        "--reject-unexpected-files",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reject any .npz files on disk not recorded in the run manifest.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.n_chunks <= 0:
        raise ValueError("--n-chunks must be positive")

    token_mode = args.tokens_dir is not None
    build_id = _validate_build_id(args.build_id) if args.build_id is not None else None
    source_path = Path(args.tokens_dir if token_mode else args.source_dir).resolve()
    source_type = "preencoded_tokens" if token_mode else "stroke5"
    overlength_policy = args.overlength_policy or ("error" if token_mode else "truncate")
    error_feedback = token_mode or bool(args.error_feedback)
    target_path = Path(args.target_dir)
    token_dict_dir = Path(args.token_dict_dir)
    target_path.mkdir(parents=True, exist_ok=True)

    codebook, current_dict_fingerprint = load_codebook_with_fingerprint(token_dict_dir / "codebook.npy")
    with (token_dict_dir / "metadata.json").open(encoding="utf-8") as handle:
        codebook_metadata = json.load(handle)
    codebook_metadata["codebook_sha256"] = current_dict_fingerprint
    codebook_size = int(len(codebook))
    motion_token_offset = 1
    pad_token_id = 0
    sep_token_id = codebook_size + 1
    sos_token_id = codebook_size + 2
    eos_token_id = codebook_size + 3
    vocab_size = codebook_size + 4

    manifest_path = discover_manifest(source_path, args.manifest)
    if manifest_path is not None:
        items_to_process, manifest_build_id = _manifest_inputs(
            manifest_path, source_path, token_mode=token_mode, build_id=build_id,
        )
        build_id = build_id or manifest_build_id
        if token_mode and args.reject_unexpected_files:
            accepted_paths = {path for path, _, _ in items_to_process}
            for disk_file in sorted(source_path.rglob("*.npz")):
                if disk_file.resolve() not in accepted_paths:
                    raise ValueError(
                        f"Unexpected untracked token file found on disk outside accepted manifest records: {disk_file}"
                    )
    else:
        if token_mode and args.reject_unexpected_files:
            raise ValueError(
                f"No manifest found in or around {source_path} and --reject-unexpected-files is enabled. "
                "A manifest is required to prevent data leakage."
            )
        items_to_process = []
        for path in sorted(source_path.rglob("*.npz")):
            sid = path.relative_to(source_path).with_suffix("").as_posix()
            items_to_process.append((_resolve_sample_file(source_path, sid, {}, token_mode=token_mode), sid, {}))
        if not items_to_process:
            raise FileNotFoundError(f"No .npz files found in {source_path}")

    prepared: list[tuple[np.ndarray, str]] = []
    rejected: list[dict[str, object]] = []
    for path, sample_id, record in items_to_process:
        rec_dict_sha256 = (
            record.get("token_dictionary_sha256")
            or record.get("token_dict_sha256")
            or record.get("codebook_sha256")
        )
        if token_mode:
            if rec_dict_sha256 and rec_dict_sha256 != current_dict_fingerprint:
                raise ValueError(
                    f"Token dictionary fingerprint mismatch in manifest record for {sample_id}: "
                    f"manifest recorded {rec_dict_sha256}, current codebook is {current_dict_fingerprint}"
                )
            expected_digest = record.get("tokens_sha256") or record.get("token_sha256")
            tokens, embedded_meta = load_token_sequence_with_metadata(path, expected_sha256=expected_digest)
            versioned = record.get("schema_version") == _MANIFEST_SCHEMA_VERSION
            expected_fields = {
                "sample_id": sample_id,
                "build_id": build_id,
                "token_dict_sha256": current_dict_fingerprint,
            }
            for key, expected in expected_fields.items():
                embedded = embedded_meta.get(key)
                if versioned and embedded is None:
                    raise ValueError(f"Versioned token file {path} is missing {key}")
                if embedded is not None and expected is not None and embedded != expected:
                    field = "Token dictionary fingerprint" if key == "token_dict_sha256" else key
                    raise ValueError(
                        f"{field} mismatch in token file {path}: embedded {embedded}, expected {expected}"
                    )
        else:
            tokens = encode_stroke5(
                load_stroke5_file(path),
                codebook,
                error_feedback=error_feedback,
            )

        if len(tokens) < 2 or int(tokens[0]) != sos_token_id or int(tokens[-1]) != eos_token_id:
            raise ValueError(f"{sample_id} must start with SOS and end with EOS")
        if int(tokens.min()) < 0 or int(tokens.max()) >= vocab_size:
            raise ValueError(f"{sample_id} contains token IDs outside [0, {vocab_size})")
        if args.max_length is not None and len(tokens) > args.max_length:
            rejection = {
                "sample_id": sample_id,
                "source_path": str(path),
                "token_length": int(len(tokens)),
                "max_length": int(args.max_length),
                "reason": "overlength",
            }
            rejected.append(rejection)
            if overlength_policy == "error":
                raise ValueError(
                    f"{sample_id} has {len(tokens)} tokens, exceeding "
                    f"max_length={args.max_length}; preprocessing refuses to truncate"
                )
            if overlength_policy == "reject":
                continue
            tokens = truncate_tokens(
                tokens,
                max_length=args.max_length,
                sep_token_id=sep_token_id,
                eos_token_id=eos_token_id,
            )
        prepared.append((tokens, sample_id))

    if not prepared:
        raise ValueError("No token sequences remained after overlength filtering")

    train_records, valid_records, test_records = build_splits(
        prepared,
        seed=args.seed,
        train_frac=args.train_frac,
        valid_frac=args.valid_frac,
        test_frac=args.test_frac,
    )

    train_tokens = [tokens for tokens, _ in train_records]
    valid_tokens = [tokens for tokens, _ in valid_records]
    test_tokens = [tokens for tokens, _ in test_records]
    train_ids = [sample_id for _, sample_id in train_records]
    valid_ids = [sample_id for _, sample_id in valid_records]
    test_ids = [sample_id for _, sample_id in test_records]

    train_labels = [0] * len(train_tokens)
    valid_labels = [0] * len(valid_tokens)
    test_labels = [0] * len(test_tokens)

    if build_id is None:
        build_id = f"build_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    version_prefix = f"versions/{build_id}"
    report_name = "preparation_report.json"
    report_path = f"{version_prefix}/{report_name}"
    with _stage_publication(target_path, build_id) as staging_dir:
        train_chunks = chunk_sketch_data(
            list(zip(train_tokens, train_ids)),
            train_labels,
            args.n_chunks,
        )
        train_chunk_names: list[str] = []
        train_chunk_counts: list[int] = []
        for chunk_idx, (chunk_records, chunk_labels) in enumerate(train_chunks):
            chunk_tokens = [tokens for tokens, _ in chunk_records]
            chunk_ids = [sample_id for _, sample_id in chunk_records]
            chunk_name = f"train_{chunk_idx:03}.npz"
            train_chunk_names.append(f"{version_prefix}/{chunk_name}")
            train_chunk_counts.append(len(chunk_tokens))
            save_chunk(
                staging_dir / chunk_name,
                chunk_tokens,
                chunk_labels.tolist(),
                chunk_ids,
            )

        save_chunk(staging_dir / "valid.npz", valid_tokens, valid_labels, valid_ids)
        save_chunk(staging_dir / "test.npz", test_tokens, test_labels, test_ids)
        valid_chunk_name = f"{version_prefix}/valid.npz"
        test_chunk_name = f"{version_prefix}/test.npz"

        temp_meta = staging_dir / "meta.npz"
        np.savez(
            temp_meta,
            schema_version=_DATASET_SCHEMA_VERSION,
            is_published=True,
            build_id=build_id,
            report_file=report_path,
            dictionary_fingerprint=current_dict_fingerprint,
            train_chunks=np.asarray(train_chunk_names, dtype=str),
            train_sample_ids=np.asarray(train_ids, dtype=str),
            train_chunk_counts=np.asarray(train_chunk_counts, dtype=np.int32),
            valid_chunks=np.asarray([valid_chunk_name]),
            valid_chunk_counts=np.asarray([len(valid_tokens)], dtype=np.int32),
            valid_sample_ids=np.asarray(valid_ids, dtype=str),
            test_chunks=np.asarray([test_chunk_name]),
            test_chunk_counts=np.asarray([len(test_tokens)], dtype=np.int32),
            test_sample_ids=np.asarray(test_ids, dtype=str),
            format="tok_dict",
            codebook_size=codebook_size,
            motion_token_offset=motion_token_offset,
            pad_token_id=pad_token_id,
            sep_token_id=sep_token_id,
            sos_token_id=sos_token_id,
            eos_token_id=eos_token_id,
            vocab_size=vocab_size,
            codebook_metadata=np.asarray(codebook_metadata, dtype=object),
            class_names=np.asarray(["anime"], dtype=object),
            n_classes=int(args.n_classes),
            n_samples_train=len(train_tokens),
            n_samples_valid=len(valid_tokens),
            n_samples_test=len(test_tokens),
            max_length=int(args.max_length),
            overlength_policy=overlength_policy,
            error_feedback=error_feedback,
            source_type=source_type,
            n_samples_rejected=len(rejected),
        )

        report = {
            "schema_version": _DATASET_SCHEMA_VERSION,
            "build_id": build_id,
            "source_dir": str(source_path),
            "source_type": source_type,
            "manifest_path": str(manifest_path.resolve()) if manifest_path else None,
            "target_dir": str(target_path),
            "max_length": int(args.max_length),
            "overlength_policy": overlength_policy,
            "error_feedback": error_feedback,
            "accepted": len(prepared),
            "rejected": rejected,
            "split_counts": {
                "train": len(train_tokens),
                "valid": len(valid_tokens),
                "test": len(test_tokens),
            },
            "train_chunks": train_chunk_names,
            "train_chunk_counts": train_chunk_counts,
            "valid_chunks": [valid_chunk_name],
            "test_chunks": [test_chunk_name],
            "dictionary_fingerprint": current_dict_fingerprint,
        }
        (staging_dir / report_name).write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    print(f"Saved tok-dict Sketchformer data (build_id={build_id}) to {target_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

