"""Deterministic serial/parallel centerline preprocessing equivalence eval."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np


def _add_project_to_path() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").exists() and (parent / "pipeline").exists():
            sys.path.insert(0, str(parent))
            return parent
    raise RuntimeError("Could not find project root")


_add_project_to_path()

from pipeline.workflow import run_pipeline
from utils.io import load_stroke5


def _write_line_sketch(path: Path, *, index: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((64, 64), 255, dtype=np.uint8)
    if index % 2:
        cv2.line(
            image,
            (8, 8 + index),
            (55, max(12, 52 - index)),
            0,
            thickness=3,
        )
    else:
        cv2.line(image, (8, 12 + index), (55, 12 + index), 0, thickness=3)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Could not write fixture image: {path}")


def _write_codebook(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    axes = (-0.5, 0.0, 0.5)
    codebook = np.asarray([(x, y) for x in axes for y in axes], dtype=np.float32)
    np.save(path / "codebook.npy", codebook)


def _load_manifest(path: Path) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _normalize_manifest(records: list[dict[str, object]]) -> list[dict[str, object]]:
    run_fields = {"build_id", "stroke5_path", "tokens_path", "tokens_sha256"}
    return [{key: value for key, value in record.items() if key not in run_fields} for record in records]


def _verify_run_archives(
    root: Path,
    records: list[dict[str, object]],
    *,
    build_id: str,
    codebook_sha256: str,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    samples = {}
    expected_paths = {"stroke5": set(), "tokens": set()}
    for record in records:
        sample_id = str(record["sample_id"])
        if sample_id != Path(str(record["source_relative_path"])).with_suffix("").as_posix():
            raise AssertionError(f"Sample ID does not match its source path: {record}")
        if (
            record["schema_version"] != 3
            or record["build_id"] != build_id
            or record["token_dictionary_sha256"] != codebook_sha256
        ):
            raise AssertionError(f"Invalid manifest provenance for {sample_id}: {record}")
        if record["status"] != "accepted":
            continue
        if sample_id in samples:
            raise AssertionError(f"Duplicate accepted sample: {sample_id}")

        paths = {}
        for kind in expected_paths:
            path = root / kind / f"{sample_id}.npz"
            if record[f"{kind}_path"] != str(path):
                raise AssertionError(f"Unexpected {kind} path for {sample_id}: {record}")
            expected_paths[kind].add(path)
            paths[kind] = path

        token_bytes = paths["tokens"].read_bytes()
        if hashlib.sha256(token_bytes).hexdigest() != record["tokens_sha256"]:
            raise AssertionError(f"Token archive hash does not match its manifest: {sample_id}")
        with np.load(io.BytesIO(token_bytes), allow_pickle=False) as archive:
            for key, expected in (
                ("build_id", build_id),
                ("sample_id", sample_id),
                ("token_dict_sha256", codebook_sha256),
            ):
                if archive[key].shape != () or archive[key].item() != expected:
                    raise AssertionError(f"Token archive {key} does not match its manifest: {sample_id}")
            tokens = archive["tokens"]
        samples[sample_id] = (load_stroke5(paths["stroke5"]), tokens)

    for kind, paths in expected_paths.items():
        if set((root / kind).rglob("*.npz")) != paths:
            raise AssertionError(f"{kind} archives do not match accepted samples in {root}")
    return samples


def main() -> int:
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir).resolve()
        sketches = root / "sketches"
        codebook = root / "codebook"
        _write_codebook(codebook)
        for index in range(6):
            directory = sketches / ("a" if index % 2 == 0 else "b")
            _write_line_sketch(directory / f"sketch_{index}.png", index=index)
        (sketches / "broken.png").write_bytes(b"not an image")

        common = {
            "sketches_dir": sketches,
            "sketch_token_dir": codebook,
            "n_sketches": 7,
            "ordering": "continuity",
            "rdp_epsilon": 2.0,
            "seed": 42,
            "vectorizer": "centerline",
            "threshold_profile": "hysteresis",
            "max_token_length": 4096,
            "max_geometry_error": 2.0,
            "token_dict_dir": codebook,
            "fail_on_overlength": False,
            "extractor_name": "parallel-eval",
        }
        serial_root = root / "serial"
        parallel_root = root / "parallel"

        serial_start = time.perf_counter()
        run_pipeline(
            **common,
            stroke5_dir=serial_root / "stroke5",
            manifest_path=serial_root / "manifest.jsonl",
            num_workers=1,
            build_id="serial",
        )
        serial_seconds = time.perf_counter() - serial_start

        parallel_start = time.perf_counter()
        run_pipeline(
            **common,
            stroke5_dir=parallel_root / "stroke5",
            manifest_path=parallel_root / "manifest.jsonl",
            num_workers=2,
            build_id="parallel",
        )
        parallel_seconds = time.perf_counter() - parallel_start

        serial_records = _load_manifest(serial_root / "manifest.jsonl")
        parallel_records = _load_manifest(parallel_root / "manifest.jsonl")
        codebook_sha256 = hashlib.sha256((codebook / "codebook.npy").read_bytes()).hexdigest()
        serial_samples = _verify_run_archives(
            serial_root, serial_records, build_id="serial", codebook_sha256=codebook_sha256
        )
        parallel_samples = _verify_run_archives(
            parallel_root, parallel_records, build_id="parallel", codebook_sha256=codebook_sha256
        )
        if _normalize_manifest(serial_records) != _normalize_manifest(parallel_records):
            raise AssertionError("Serial and parallel manifests differ")
        for sample_id, (serial_stroke, serial_tokens) in serial_samples.items():
            parallel_stroke, parallel_tokens = parallel_samples[sample_id]
            np.testing.assert_array_equal(serial_stroke, parallel_stroke)
            np.testing.assert_array_equal(serial_tokens, parallel_tokens)
        statuses = [str(record["status"]) for record in serial_records]
        if statuses.count("accepted") != 6 or statuses.count("error") != 1:
            raise AssertionError(f"Unexpected manifest statuses: {statuses}")

        report = {
            "eval": "parallel_preprocessing",
            "status": "pass",
            "attempted": len(serial_records),
            "accepted": statuses.count("accepted"),
            "errors": statuses.count("error"),
            "stroke_archives": len(serial_samples),
            "token_archives": len(serial_samples),
            "serial_seconds": serial_seconds,
            "parallel_seconds": parallel_seconds,
            "observed_speedup": serial_seconds / max(parallel_seconds, 1.0e-9),
        }
        print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
