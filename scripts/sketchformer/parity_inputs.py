"""Bind the short-sequence parity inputs to a published tok-dict build."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from dataloaders.dataset_snapshot import DatasetSnapshot
from dataloaders.transforms import TokenSequenceTransform


WIDTH = 200
LAYOUT = {"codebook_size": 1000, "pad_token_id": 0, "motion_token_offset": 1,
          "sep_token_id": 1001, "sos_token_id": 1002, "eos_token_id": 1003,
          "vocab_size": 1004}
LAYOUT_JSON = json.dumps(LAYOUT, sort_keys=True, separators=(",", ":"))
LOGIT_LAYOUT = "tokens[:, :-1] predict tokens[:, 1:]"
PREPROCESSING = "prepared_tok_dict_no_augmentation_sos_eos_pad200"
SPLITS = ("train", "valid", "test")
DEFAULT_CODEBOOK = Path("data/processed/sketch_token/codebook.npy")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def released_codebook(original_dictionary: Path, codebook: Path) -> tuple[int, str, str]:
    """Check the exact codebook bytes and the release's ordered cluster centers."""
    from prep_data.sketch_token.create_token_dict import (
        load_codebook_with_fingerprint,
        load_original_token_dict_centers,
    )

    centers = load_original_token_dict_centers(original_dictionary)
    exported, codebook_sha = load_codebook_with_fingerprint(codebook)
    if not np.array_equal(centers, exported):
        raise ValueError("Codebook differs from released original token_dict.pkl ordered cluster centers")
    return len(centers), file_sha256(original_dictionary), codebook_sha


def _dictionary_identity(original_dictionary: Path, codebook: Path) -> dict:
    size, original_sha, codebook_sha = released_codebook(original_dictionary, codebook)
    if size != LAYOUT["codebook_size"]:
        raise ValueError("Parity requires the released 1000-center codebook")
    return {"original_dictionary_sha256": original_sha, "codebook_sha256": codebook_sha}


def _snapshot(data_root: Path, build_id: str, codebook_sha: str) -> DatasetSnapshot:
    if not isinstance(build_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", build_id):
        raise ValueError("Parity inputs require a published tok-dict build ID")
    snapshot = DatasetSnapshot(data_root, f"versions/{build_id}/meta.npz")
    if not snapshot.published or not snapshot.token_format or snapshot.metadata.get("build_id") != build_id:
        raise ValueError("Parity requires a published tok-dict dataset build")
    if snapshot.metadata.get("dictionary_fingerprint") != codebook_sha:
        raise ValueError("Prepared dataset dictionary_fingerprint does not match the released codebook")
    if any(snapshot.metadata.get(key) != value for key, value in LAYOUT.items()):
        raise ValueError("Published token layout differs from the released tokenizer")
    return snapshot


def _prepare_row(sequence: np.ndarray, transform: TokenSequenceTransform) -> np.ndarray:
    stored = np.asarray(sequence)
    if stored.ndim != 1:
        raise ValueError("Prepared tokens must be a one-dimensional integer sequence")
    # The publisher's object array gives object-valued rows when lengths coincide.
    if stored.dtype.kind == "O" and all(
        isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))
        for value in stored
    ):
        stored = stored.astype(np.int64)
    if stored.dtype.kind not in "iu":
        raise ValueError("Prepared tokens must be a one-dimensional integer sequence")
    return transform({"tokens": np.trim_zeros(stored, trim="b")})["tokens"]


def _transform(split: str) -> TokenSequenceTransform:
    return TokenSequenceTransform(split=split, sos_token_id=LAYOUT["sos_token_id"],
                                  eos_token_id=LAYOUT["eos_token_id"])


def _verify_real_samples(meta: dict, tokens: np.ndarray, lengths: np.ndarray, ids: list[str], data_root: Path) -> None:
    split = meta.get("dataset_split")
    if split not in SPLITS:
        raise ValueError("Parity inputs require a valid dataset split")
    snapshot = _snapshot(data_root, meta.get("dataset_build_id"), meta["codebook_sha256"])
    if meta.get("dataset_metadata_sha256") != file_sha256(snapshot.metadata_path):
        raise ValueError("Pinned published dataset metadata changed")
    files = snapshot.resolve_files(split)
    registered = {path.relative_to(snapshot.root).as_posix() for path in files}
    rows, hashes = meta.get("source_rows"), meta.get("dataset_files_sha256")
    if not isinstance(rows, list) or len(rows) != len(ids) or not isinstance(hashes, dict):
        raise ValueError("Real inputs require source rows and hashed prepared dataset files")
    by_file = {}
    for position, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError("Invalid real sample source row")
        name, index = row.get("file"), row.get("index")
        if not isinstance(name, str) or name not in registered or type(index) is not int or index < 0:
            raise ValueError("Invalid registered source file or row index")
        by_file.setdefault(name, []).append((position, index))
    if hashes.keys() != by_file.keys():
        raise ValueError("Prepared dataset hashes must name the exact selected chunks")
    for name, digest in hashes.items():
        path = snapshot.root / name
        if digest != file_sha256(path):
            raise ValueError(f"Prepared dataset source changed: {path}")
    transform = _transform(split)
    for path, sequences, source_ids in snapshot.iter_chunks(split, files, require_labels=True):
        name = path.relative_to(snapshot.root).as_posix()
        for position, index in by_file.pop(name, ()):
            if index >= len(sequences):
                raise ValueError(f"Prepared dataset row out of range: {path}:{index}")
            expected = _prepare_row(sequences[index], transform)
            if str(source_ids[index]) != ids[position] or not np.array_equal(expected, tokens[position, :lengths[position]]):
                raise ValueError(f"Parity input differs from real prepared sample: {path}:{index}")
        if not by_file:
            break


def validate_input(path: Path, *, data_root: Path, original_dictionary: Path, codebook: Path) -> dict:
    with np.load(path, allow_pickle=False) as payload:
        required = {"tokens", "lengths", "sample_ids", "metadata"}
        if not required.issubset(payload.files):
            raise ValueError(f"Real input artifact requires {sorted(required)}")
        tokens, lengths, sample_ids = (payload[key] for key in ("tokens", "lengths", "sample_ids"))
        meta = json.loads(str(payload["metadata"].item()))
    identity = _dictionary_identity(original_dictionary, codebook)
    if not isinstance(meta, dict) or any(meta.get(key) != value for key, value in identity.items()):
        raise ValueError("Input dictionary/codebook identity does not match original dictionary")
    if meta.get("token_layout") != LAYOUT or meta.get("preprocessing") != PREPROCESSING:
        raise ValueError("Input token layout or preprocessing is not the original short-sequence contract")
    if tokens.ndim != 2 or tokens.shape[1] != WIDTH or tokens.dtype.kind not in "iu":
        raise ValueError("Input tokens must be integer [N,200]")
    n = len(tokens)
    if not n or lengths.shape != (n,) or lengths.dtype.kind not in "iu" or sample_ids.shape != (n,) or sample_ids.dtype.kind != "U":
        raise ValueError("Input requires nonempty aligned string sample IDs and integer lengths")
    ids = sample_ids.tolist()
    if not all(ids) or len(set(ids)) != n:
        raise ValueError("Sample IDs must be nonempty and unique")
    if np.any((lengths < 3) | (lengths > WIDTH)) or np.any(tokens < 0) or np.any(tokens >= LAYOUT["vocab_size"]):
        raise ValueError("Invalid short sequence length or token ID")
    lengths = lengths.astype(np.int64, copy=False)
    valid = np.arange(WIDTH)[None, :] < lengths[:, None]
    if np.any(tokens[:, 0] != LAYOUT["sos_token_id"]) or np.any(tokens[np.arange(n), lengths - 1] != LAYOUT["eos_token_id"]):
        raise ValueError("Sequences require SOS at start and EOS at last valid position")
    if np.any(tokens[valid] == LAYOUT["pad_token_id"]) or np.any(tokens[~valid] != LAYOUT["pad_token_id"]):
        raise ValueError("Incorrect padding inside or outside valid sequence")
    if np.any(tokens[:, 1:] == LAYOUT["sos_token_id"]):
        raise ValueError("Interior SOS token")
    interior = np.arange(WIDTH - 1)[None, :] < (lengths - 1)[:, None]
    if np.any(tokens[:, :-1][interior] == LAYOUT["eos_token_id"]):
        raise ValueError("Interior EOS token")
    _verify_real_samples(meta, tokens, lengths, ids, data_root)
    return {"tokens": tokens.astype(np.int64, copy=False), "lengths": lengths,
            "sample_ids": sample_ids, "metadata": meta}


def select_real_sequences(data_root: Path, split: str, samples: int, original_dictionary: Path,
                          codebook: Path, output: Path) -> None:
    if samples < 1:
        raise ValueError("--samples must be positive")
    if split not in SPLITS:
        raise ValueError("Unsupported dataset split")
    identity = _dictionary_identity(original_dictionary, codebook)
    active = DatasetSnapshot(data_root)
    snapshot = _snapshot(data_root, active.metadata.get("build_id"), identity["codebook_sha256"])
    transform = _transform(split)
    tokens = np.zeros((samples, WIDTH), dtype=np.int64)
    lengths, selected_ids, rows, hashes = [], [], [], {}
    for path, sequences, ids in snapshot.iter_chunks(split, snapshot.resolve_files(split), require_labels=True):
        name = path.relative_to(snapshot.root).as_posix()
        for index, sequence in enumerate(sequences):
            prepared = _prepare_row(sequence, transform)
            if not 3 <= len(prepared) <= WIDTH:
                continue
            tokens[len(lengths), :len(prepared)] = prepared
            lengths.append(len(prepared))
            selected_ids.append(str(ids[index]))
            rows.append({"file": name, "index": index})
            if name not in hashes:
                hashes[name] = file_sha256(path)
            if len(lengths) == samples:
                break
        if len(lengths) == samples:
            break
    if len(lengths) != samples:
        raise ValueError(f"Only {len(lengths)} eligible real short sequences found (requested {samples})")
    metadata = {
        **identity, "token_layout": LAYOUT, "preprocessing": PREPROCESSING,
        "dataset_split": split, "dataset_build_id": snapshot.metadata["build_id"],
        "dataset_metadata_sha256": file_sha256(snapshot.metadata_path),
        "dataset_files_sha256": hashes, "source_rows": rows,
    }
    if output.suffix != ".npz":
        raise ValueError("Parity inputs must be written to an .npz file")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, tokens=tokens, lengths=np.asarray(lengths, dtype=np.int64),
             sample_ids=np.asarray(selected_ids), metadata=json.dumps(metadata, sort_keys=True))
    validate_input(output, data_root=data_root, original_dictionary=original_dictionary, codebook=codebook)


def export_identity(input_sha: str, inputs: dict, source_checkpoint_sha: str) -> dict:
    return {
        "input_sha256": input_sha,
        "source_tf_checkpoint_sha256": source_checkpoint_sha,
        "codebook_sha256": inputs["metadata"]["codebook_sha256"],
        "original_dictionary_sha256": inputs["metadata"]["original_dictionary_sha256"],
        "token_layout_json": LAYOUT_JSON,
        "logit_layout": LOGIT_LAYOUT,
    }


def write_logits(output: Path, logits: np.ndarray, inputs: dict, metadata: dict) -> None:
    expected = (len(inputs["lengths"]), WIDTH - 1, LAYOUT["vocab_size"])
    if logits.shape != expected or logits.dtype != np.float32:
        raise ValueError(f"Expected float32 logits shaped {expected}; got {logits.dtype} {logits.shape}")
    if output.suffix != ".npz":
        raise ValueError("Parity logits must be written to an .npz file")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, logits=logits, tokens=inputs["tokens"], lengths=inputs["lengths"],
             sample_ids=inputs["sample_ids"], metadata=json.dumps(metadata, sort_keys=True))
