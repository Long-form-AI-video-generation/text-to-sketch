"""Tests for Issue #13: Data leakage prevention across runs and rebuilds."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from dataloaders.stroke_sequence_dataset import StrokeSequenceDataset
from prep_data.prepare_sketchformer_tokens import main as prepare_tokens_main
from prep_data.sketch_token.create_token_dict import compute_codebook_fingerprint
from utils.io import save_token_sequence


class DataLeakageIssue13Test(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp_dir.name)
        self.token_dict_dir = self.root / "token_dict"
        self.token_dict_dir.mkdir(parents=True, exist_ok=True)

        self.codebook_size = 16
        self.codebook = np.zeros((self.codebook_size, 2), dtype=np.float32)
        for i in range(self.codebook_size):
            self.codebook[i] = [float(i) * 0.1, float(i) * 0.1]
        np.save(self.token_dict_dir / "codebook.npy", self.codebook)
        self.codebook_sha256 = compute_codebook_fingerprint(self.token_dict_dir / "codebook.npy")
        (self.token_dict_dir / "metadata.json").write_text(
            json.dumps({"codebook_size": self.codebook_size, "codebook_sha256": self.codebook_sha256}),
            encoding="utf-8",
        )

        self.sos = self.codebook_size + 2  # 18
        self.eos = self.codebook_size + 3  # 19

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def _make_valid_tokens(self, length: int = 10) -> np.ndarray:
        seq = [self.sos] + [((i % 16) + 1) for i in range(length - 2)] + [self.eos]
        return np.asarray(seq, dtype=np.int64)

    def test_accepted_then_rejected_across_runs_does_not_leak(self) -> None:
        """Scenario 1: Sample B was accepted in Run 1, but rejected in Run 2.
        Run 2 manifest marks B as rejected. B's old .npz file remains on disk.
        Verify new dataset build excludes B, contains only Picture A, and leaves B.npz untouched.
        """
        tokens_dir = self.root / "tokens"
        tokens_dir.mkdir(parents=True, exist_ok=True)
        target_dir = self.root / "chunks"

        tokens_a = self._make_valid_tokens(8)
        tokens_b = self._make_valid_tokens(12)

        file_a = tokens_dir / "picture_a.npz"
        file_b = tokens_dir / "picture_b.npz"

        # Run 1: saved both picture_a and picture_b
        save_token_sequence(tokens_a, file_a, build_id="run_1", token_dict_sha256=self.codebook_sha256, sample_id="picture_a")
        save_token_sequence(tokens_b, file_b, build_id="run_1", token_dict_sha256=self.codebook_sha256, sample_id="picture_b")

        # Run 2 has isolated inputs; the previous run remains elsewhere.
        run2_dir = self.root / "tokens_run2"
        run2_dir.mkdir()
        file_a = run2_dir / "picture_a.npz"
        save_token_sequence(tokens_a, file_a, build_id="run_2", token_dict_sha256=self.codebook_sha256, sample_id="picture_a")
        b_stat_before = file_b.stat()

        manifest_path = run2_dir / "manifest.jsonl"
        records = [
            {
                "sample_id": "picture_a",
                "status": "accepted",
                "build_id": "run_2",
                "token_dict_sha256": self.codebook_sha256,
                "tokens_path": str(file_a),
                "tokens_sha256": hashlib.sha256(file_a.read_bytes()).hexdigest(),
            },
            {
                "sample_id": "picture_b",
                "status": "rejected",
                "accepted": True,
                "build_id": "run_2",
                "rejection_reason": "overlength",
            },
        ]
        with manifest_path.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

        ret = prepare_tokens_main([
            "--tokens-dir", str(run2_dir),
            "--token-dict-dir", str(self.token_dict_dir),
            "--target-dir", str(target_dir),
            "--n-chunks", "1",
            "--train-frac", "1.0",
            "--valid-frac", "0.0",
            "--test-frac", "0.0",
            "--build-id", "run_2",
        ])
        self.assertEqual(ret, 0)

        self.assertTrue(file_b.exists())
        self.assertEqual(file_b.stat().st_size, b_stat_before.st_size)

        dataset = StrokeSequenceDataset(target_dir, split="train")
        self.assertEqual(len(dataset), 1)
        self.assertEqual(dataset[0]["sample_id"], "picture_a")

    def test_smaller_rebuild_ignores_stale_chunks_and_preserves_previous(self) -> None:
        """A smaller rebuild only exposes its own chunks, but the first version remains readable."""
        tokens_dir = self.root / "tokens_rebuild"
        tokens_dir.mkdir(parents=True, exist_ok=True)
        target_dir = self.root / "chunks_rebuild"

        records_1 = []
        for i in range(12):
            sid = f"sample_{i:02d}"
            fpath = tokens_dir / f"{sid}.npz"
            tok = self._make_valid_tokens(10)
            save_token_sequence(tok, fpath, build_id="build_1", token_dict_sha256=self.codebook_sha256, sample_id=sid)
            records_1.append({
                "sample_id": sid,
                "status": "accepted",
                "build_id": "build_1",
                "tokens_sha256": hashlib.sha256(fpath.read_bytes()).hexdigest(),
                "token_dict_sha256": self.codebook_sha256,
            })
        manifest_path = tokens_dir / "manifest.jsonl"
        with manifest_path.open("w", encoding="utf-8") as f:
            for r in records_1:
                f.write(json.dumps(r) + "\n")

        prepare_tokens_main([
            "--tokens-dir", str(tokens_dir),
            "--token-dict-dir", str(self.token_dict_dir),
            "--target-dir", str(target_dir),
            "--n-chunks", "4",
            "--train-frac", "1.0",
            "--valid-frac", "0.0",
            "--test-frac", "0.0",
            "--build-id", "build_1",
        ])
        ds1 = StrokeSequenceDataset(target_dir, split="train")
        self.assertEqual(len(ds1), 12)
        self.assertEqual(len(ds1.files), 4)
        first_version = target_dir / "versions" / "build_1"
        first_meta = (first_version / "meta.npz").read_bytes()
        self.assertEqual(first_meta, (target_dir / "meta.npz").read_bytes())
        self.assertEqual(
            len(StrokeSequenceDataset(target_dir, metadata_file="versions/build_1/meta.npz", split="train")),
            12,
        )

        run2_dir = self.root / "tokens_rebuild_run2"
        run2_dir.mkdir()
        records_2 = [dict(record) for record in records_1[:4]]
        for r in records_2:
            r["build_id"] = "build_2"
            fpath = run2_dir / f"{r['sample_id']}.npz"
            save_token_sequence(self._make_valid_tokens(10), fpath, build_id="build_2", token_dict_sha256=self.codebook_sha256, sample_id=r["sample_id"])
            r["tokens_sha256"] = hashlib.sha256(fpath.read_bytes()).hexdigest()
        for r in records_1[4:]:
            records_2.append({"sample_id": r["sample_id"], "status": "rejected", "build_id": "build_2"})

        manifest_path = run2_dir / "manifest.jsonl"
        with manifest_path.open("w", encoding="utf-8") as f:
            for r in records_2:
                f.write(json.dumps(r) + "\n")

        prepare_tokens_main([
            "--tokens-dir", str(run2_dir),
            "--token-dict-dir", str(self.token_dict_dir),
            "--target-dir", str(target_dir),
            "--n-chunks", "2",
            "--train-frac", "1.0",
            "--valid-frac", "0.0",
            "--test-frac", "0.0",
            "--build-id", "build_2",
        ])

        self.assertEqual(list(target_dir.glob("*.npz")), [target_dir / "meta.npz"])
        self.assertEqual((first_version / "meta.npz").read_bytes(), first_meta)

        ds2 = StrokeSequenceDataset(target_dir, split="train")
        self.assertEqual(len(ds2), 4)
        self.assertEqual(len(ds2.files), 2)
        with np.load(target_dir / "meta.npz", allow_pickle=False) as meta:
            registered_paths = meta["train_chunks"].tolist()
            self.assertEqual([target_dir / path for path in registered_paths], ds2.files)
            report = json.loads((target_dir / meta["report_file"].item()).read_text(encoding="utf-8"))
        self.assertEqual(report["train_chunks"], registered_paths)
        self.assertEqual(report["build_id"], "build_2")
        self.assertEqual(
            len(StrokeSequenceDataset(
                target_dir,
                split="train",
                metadata_file="versions/build_1/meta.npz",
            )),
            12,
        )

    def test_duplicate_drawing_ids_in_manifest_raises_value_error(self) -> None:
        """Scenario 3: Duplicate IDs in manifest must fail fast."""
        tokens_dir = self.root / "tokens_dup"
        tokens_dir.mkdir(parents=True, exist_ok=True)
        target_dir = self.root / "chunks_dup"

        manifest_path = tokens_dir / "manifest.jsonl"
        with manifest_path.open("w", encoding="utf-8") as f:
            f.write(json.dumps({"sample_id": "dup_1", "status": "accepted"}) + "\n")
            f.write(json.dumps({"sample_id": "dup_1", "status": "accepted"}) + "\n")

        with self.assertRaisesRegex(ValueError, "Duplicate drawing IDs detected in manifest"):
            prepare_tokens_main([
                "--tokens-dir", str(tokens_dir),
                "--token-dict-dir", str(self.token_dict_dir),
                "--target-dir", str(target_dir),
            ])

    def test_missing_token_file_for_accepted_sample_raises_file_not_found(self) -> None:
        """Scenario 4: Missing token file for an accepted manifest record raises FileNotFoundError."""
        tokens_dir = self.root / "tokens_missing"
        tokens_dir.mkdir(parents=True, exist_ok=True)
        target_dir = self.root / "chunks_missing"

        manifest_path = tokens_dir / "manifest.jsonl"
        manifest_path.write_text(
            json.dumps({"sample_id": "ghost_sample", "status": "accepted"}) + "\n",
            encoding="utf-8",
        )

        with self.assertRaisesRegex(FileNotFoundError, "Missing token file for accepted sample"):
            prepare_tokens_main([
                "--tokens-dir", str(tokens_dir),
                "--token-dict-dir", str(self.token_dict_dir),
                "--target-dir", str(target_dir),
            ])

    def test_changed_token_dictionary_raises_value_error(self) -> None:
        """Scenario 5: Changed token dictionary fingerprint raises ValueError."""
        tokens_dir = self.root / "tokens_dict_mismatch"
        tokens_dir.mkdir(parents=True, exist_ok=True)
        target_dir = self.root / "chunks_dict_mismatch"

        fpath = tokens_dir / "s1.npz"
        save_token_sequence(self._make_valid_tokens(8), fpath, token_dict_sha256="wrong_hash_12345", sample_id="s1")

        manifest_path = tokens_dir / "manifest.jsonl"
        manifest_path.write_text(
            json.dumps({
                "sample_id": "s1",
                "status": "accepted",
                "token_dict_sha256": "wrong_hash_12345",
                "tokens_sha256": hashlib.sha256(fpath.read_bytes()).hexdigest(),
            }) + "\n",
            encoding="utf-8",
        )

        with self.assertRaisesRegex(ValueError, "Token dictionary fingerprint mismatch"):
            prepare_tokens_main([
                "--tokens-dir", str(tokens_dir),
                "--token-dict-dir", str(self.token_dict_dir),
                "--target-dir", str(target_dir),
            ])

    def test_tokens_sha256_mismatch_raises_value_error(self) -> None:
        """Refinement 2: tokens_sha256 mismatch raises ValueError."""
        tokens_dir = self.root / "tokens_hash_mismatch"
        tokens_dir.mkdir(parents=True, exist_ok=True)
        target_dir = self.root / "chunks_hash_mismatch"

        fpath = tokens_dir / "s1.npz"
        fpath.write_bytes(b"not a NumPy archive")

        manifest_path = tokens_dir / "manifest.jsonl"
        manifest_path.write_text(
            json.dumps({
                "sample_id": "s1",
                "status": "accepted",
                "tokens_sha256": "tampered_sha256_hash",
                "token_dict_sha256": self.codebook_sha256,
            }) + "\n",
            encoding="utf-8",
        )

        with self.assertRaisesRegex(ValueError, "SHA-256 hash mismatch"):
            prepare_tokens_main([
                "--tokens-dir", str(tokens_dir),
                "--token-dict-dir", str(self.token_dict_dir),
                "--target-dir", str(target_dir),
            ])

    def test_untracked_unexpected_file_rejected_by_default(self) -> None:
        """Refinement 1: Untracked file in tokens_dir not in manifest raises ValueError by default."""
        tokens_dir = self.root / "tokens_untracked"
        tokens_dir.mkdir(parents=True, exist_ok=True)
        target_dir = self.root / "chunks_untracked"

        tracked_path = tokens_dir / "tracked.npz"
        save_token_sequence(self._make_valid_tokens(8), tracked_path, token_dict_sha256=self.codebook_sha256, sample_id="tracked")

        untracked_path = tokens_dir / "surprise_leak.npz"
        save_token_sequence(self._make_valid_tokens(8), untracked_path, token_dict_sha256=self.codebook_sha256, sample_id="surprise_leak")

        manifest_path = tokens_dir / "manifest.jsonl"
        manifest_path.write_text(
            json.dumps({
                "sample_id": "tracked",
                "status": "accepted",
                "tokens_sha256": hashlib.sha256(tracked_path.read_bytes()).hexdigest(),
                "token_dict_sha256": self.codebook_sha256,
            }) + "\n",
            encoding="utf-8",
        )

        with self.assertRaisesRegex(ValueError, "Unexpected untracked token file found on disk"):
            prepare_tokens_main([
                "--tokens-dir", str(tokens_dir),
                "--token-dict-dir", str(self.token_dict_dir),
                "--target-dir", str(target_dir),
            ])

    def test_interrupted_build_without_publication_marker_rejected(self) -> None:
        """Scenario 6: Interrupted or unpublished build raises RuntimeError when loaded."""
        target_dir = self.root / "chunks_interrupted"
        target_dir.mkdir(parents=True, exist_ok=True)

        np.savez_compressed(target_dir / "train_000.npz", x=np.asarray([[1, 2]], dtype=object), y=np.asarray([0]))
        # Case A: no meta.npz at all
        with self.assertRaisesRegex(RuntimeError, "not published or build was interrupted"):
            StrokeSequenceDataset(target_dir, split="train", format_type="tok_dict")

        # Case B: meta.npz exists but is_published=False
        np.savez(target_dir / "meta.npz", format="tok_dict", is_published=False)
        with self.assertRaisesRegex(RuntimeError, "not published or build was interrupted"):
            StrokeSequenceDataset(target_dir, split="train", format_type="tok_dict")
        with self.assertRaisesRegex(RuntimeError, "not published or build was interrupted"):
            StrokeSequenceDataset(target_dir, split="train")

    def test_old_user_files_in_target_dir_are_preserved(self) -> None:
        """Scenario 7: User data, notes, and previous versions in target_dir are not destroyed."""
        tokens_dir = self.root / "tokens_preserve"
        tokens_dir.mkdir(parents=True, exist_ok=True)
        target_dir = self.root / "chunks_preserve"
        target_dir.mkdir(parents=True, exist_ok=True)

        user_readme = target_dir / "README.txt"
        user_readme.write_text("My custom notes", encoding="utf-8")
        user_code = target_dir / "my_custom_script.py"
        user_code.write_text("print('hello')", encoding="utf-8")

        fpath = tokens_dir / "s1.npz"
        save_token_sequence(self._make_valid_tokens(8), fpath, token_dict_sha256=self.codebook_sha256, sample_id="s1")
        manifest_path = tokens_dir / "manifest.jsonl"
        manifest_path.write_text(
            json.dumps({
                "sample_id": "s1",
                "status": "accepted",
                "tokens_sha256": hashlib.sha256(fpath.read_bytes()).hexdigest(),
                "token_dict_sha256": self.codebook_sha256,
            }) + "\n",
            encoding="utf-8",
        )

        prepare_tokens_main([
            "--tokens-dir", str(tokens_dir),
            "--token-dict-dir", str(self.token_dict_dir),
            "--target-dir", str(target_dir),
            "--n-chunks", "1",
            "--train-frac", "1.0",
            "--valid-frac", "0.0",
            "--test-frac", "0.0",
        ])

        self.assertTrue(user_readme.is_file())
        self.assertEqual(user_readme.read_text(encoding="utf-8"), "My custom notes")
        self.assertTrue(user_code.is_file())
        self.assertEqual(user_code.read_text(encoding="utf-8"), "print('hello')")

    def test_preprocessing_manifest_discovered_automatically(self) -> None:
        """Finding 1: preprocessing_manifest.jsonl discovered automatically in tokens parent dir."""
        pipeline_output = self.root / "pipeline_run"
        tokens_dir = pipeline_output / "tokens"
        tokens_dir.mkdir(parents=True, exist_ok=True)
        target_dir = self.root / "chunks_auto_manifest"

        fpath = tokens_dir / "sample_auto.npz"
        save_token_sequence(self._make_valid_tokens(8), fpath, build_id="auto_build_1", token_dict_sha256=self.codebook_sha256, sample_id="sample_auto")

        # preprocessing_manifest.jsonl written in pipeline_output (parent of tokens_dir)
        manifest_path = pipeline_output / "preprocessing_manifest.jsonl"
        manifest_path.write_text(
            json.dumps({
                "sample_id": "sample_auto",
                "status": "accepted",
                "schema_version": 3,
                "build_id": "auto_build_1",
                "tokens_path": str(fpath),
                "tokens_sha256": hashlib.sha256(fpath.read_bytes()).hexdigest(),
                "token_dictionary_sha256": self.codebook_sha256,
            }) + "\n",
            encoding="utf-8",
        )

        # Run without --manifest argument
        ret = prepare_tokens_main([
            "--tokens-dir", str(tokens_dir),
            "--token-dict-dir", str(self.token_dict_dir),
            "--target-dir", str(target_dir),
            "--n-chunks", "1",
            "--train-frac", "1.0",
            "--valid-frac", "0.0",
            "--test-frac", "0.0",
        ])
        self.assertEqual(ret, 0)
        ds = StrokeSequenceDataset(target_dir, split="train")
        self.assertEqual(len(ds), 1)
        self.assertEqual(ds[0]["sample_id"], "sample_auto")

    def test_rejects_manifest_with_multiple_distinct_build_ids(self) -> None:
        """Finding 2: Manifest containing multiple distinct build IDs among accepted samples is rejected."""
        tokens_dir = self.root / "tokens_multi_build"
        tokens_dir.mkdir(parents=True, exist_ok=True)
        target_dir = self.root / "chunks_multi_build"

        fpath1 = tokens_dir / "s1.npz"
        fpath2 = tokens_dir / "s2.npz"
        save_token_sequence(self._make_valid_tokens(8), fpath1, build_id="build_A", token_dict_sha256=self.codebook_sha256, sample_id="s1")
        save_token_sequence(self._make_valid_tokens(8), fpath2, build_id="build_B", token_dict_sha256=self.codebook_sha256, sample_id="s2")

        manifest_path = tokens_dir / "manifest.jsonl"
        records = [
            {
                "sample_id": "s1",
                "status": "accepted",
                "build_id": "build_A",
                "tokens_sha256": hashlib.sha256(fpath1.read_bytes()).hexdigest(),
                "token_dict_sha256": self.codebook_sha256,
            },
            {
                "sample_id": "s2",
                "status": "accepted",
                "build_id": "build_B",
                "tokens_sha256": hashlib.sha256(fpath2.read_bytes()).hexdigest(),
                "token_dict_sha256": self.codebook_sha256,
            },
        ]
        with manifest_path.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

        with self.assertRaisesRegex(ValueError, "Multiple distinct build IDs detected among accepted records in manifest"):
            prepare_tokens_main([
                "--tokens-dir", str(tokens_dir),
                "--token-dict-dir", str(self.token_dict_dir),
                "--target-dir", str(target_dir),
            ])

    def test_rejects_manifest_with_build_id_mismatching_cli(self) -> None:
        """Finding 2: Manifest record build ID mismatch with explicit --build-id CLI argument is rejected."""
        tokens_dir = self.root / "tokens_cli_mismatch"
        tokens_dir.mkdir(parents=True, exist_ok=True)
        target_dir = self.root / "chunks_cli_mismatch"

        fpath = tokens_dir / "s1.npz"
        save_token_sequence(self._make_valid_tokens(8), fpath, build_id="build_A", token_dict_sha256=self.codebook_sha256, sample_id="s1")

        manifest_path = tokens_dir / "manifest.jsonl"
        manifest_path.write_text(
            json.dumps({
                "sample_id": "s1",
                "status": "accepted",
                "build_id": "build_A",
                "tokens_sha256": hashlib.sha256(fpath.read_bytes()).hexdigest(),
                "token_dict_sha256": self.codebook_sha256,
            }) + "\n",
            encoding="utf-8",
        )

        with self.assertRaisesRegex(ValueError, "Build ID mismatch for accepted sample 's1'"):
            prepare_tokens_main([
                "--tokens-dir", str(tokens_dir),
                "--token-dict-dir", str(self.token_dict_dir),
                "--target-dir", str(target_dir),
                "--build-id", "build_EXPECTED",
            ])

    def test_rebuild_keeps_active_chunks_immutable_until_meta_swap(self) -> None:
        """Finding 3: Active published chunks are never overwritten in-place before meta.npz is swapped."""
        tokens_dir = self.root / "tokens_immutable"
        tokens_dir.mkdir(parents=True, exist_ok=True)
        target_dir = self.root / "chunks_immutable"

        fpath1 = tokens_dir / "s1.npz"
        save_token_sequence(self._make_valid_tokens(8), fpath1, build_id="build_1", token_dict_sha256=self.codebook_sha256, sample_id="s1")

        manifest_path = tokens_dir / "manifest.jsonl"
        manifest_path.write_text(
            json.dumps({
                "sample_id": "s1",
                "status": "accepted",
                "build_id": "build_1",
                "tokens_sha256": hashlib.sha256(fpath1.read_bytes()).hexdigest(),
                "token_dict_sha256": self.codebook_sha256,
            }) + "\n",
            encoding="utf-8",
        )

        # Build 1
        prepare_tokens_main([
            "--tokens-dir", str(tokens_dir),
            "--token-dict-dir", str(self.token_dict_dir),
            "--target-dir", str(target_dir),
            "--n-chunks", "1",
            "--train-frac", "1.0",
            "--valid-frac", "0.0",
            "--test-frac", "0.0",
            "--build-id", "build_1",
        ])

        chunk_b1 = StrokeSequenceDataset(target_dir, split="train").files[0]
        self.assertTrue(chunk_b1.is_file())
        b1_content = chunk_b1.read_bytes()

        # Build 2 with different sample
        run2_dir = self.root / "tokens_immutable_run2"
        run2_dir.mkdir()
        fpath2 = run2_dir / "s2.npz"
        save_token_sequence(self._make_valid_tokens(14), fpath2, build_id="build_2", token_dict_sha256=self.codebook_sha256, sample_id="s2")
        manifest_path = run2_dir / "manifest.jsonl"
        manifest_path.write_text(
            json.dumps({
                "sample_id": "s2",
                "status": "accepted",
                "build_id": "build_2",
                "tokens_sha256": hashlib.sha256(fpath2.read_bytes()).hexdigest(),
                "token_dict_sha256": self.codebook_sha256,
            }) + "\n" +
            json.dumps({
                "sample_id": "s1",
                "status": "rejected",
                "build_id": "build_2",
            }) + "\n",
            encoding="utf-8",
        )

        prepare_tokens_main([
            "--tokens-dir", str(run2_dir),
            "--token-dict-dir", str(self.token_dict_dir),
            "--target-dir", str(target_dir),
            "--n-chunks", "1",
            "--train-frac", "1.0",
            "--valid-frac", "0.0",
            "--test-frac", "0.0",
            "--build-id", "build_2",
        ])

        # Verify build_1 chunk was never overwritten in-place
        self.assertTrue(chunk_b1.is_file())
        self.assertEqual(chunk_b1.read_bytes(), b1_content)

        ds = StrokeSequenceDataset(target_dir, split="train")
        chunk_b2 = ds.files[0]
        self.assertTrue(chunk_b2.is_file())

        self.assertNotEqual(chunk_b1, chunk_b2)
        self.assertEqual(chunk_b2.parent, target_dir / "versions" / "build_2")
        self.assertEqual(ds[0]["sample_id"], "s2")


    def test_shared_directory_rejects_leftover_rejected_artifact(self) -> None:
        source = self.root / "shared"
        source.mkdir()
        for sid, bid in (("current", "run2"), ("old", "run1")):
            save_token_sequence(
                self._make_valid_tokens(), source / f"{sid}.npz",
                build_id=bid, token_dict_sha256=self.codebook_sha256, sample_id=sid,
            )
        current = source / "current.npz"
        (source / "manifest.jsonl").write_text(
            json.dumps({"sample_id": "current", "status": "accepted", "build_id": "run2",
                        "tokens_sha256": hashlib.sha256(current.read_bytes()).hexdigest()}) + "\n"
            + json.dumps({"sample_id": "old", "status": "rejected", "build_id": "run2"}) + "\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "Unexpected untracked token file.*old.npz"):
            prepare_tokens_main([
                "--tokens-dir", str(source), "--token-dict-dir", str(self.token_dict_dir),
                "--target-dir", str(self.root / "shared_output"),
            ])

    def test_versioned_manifest_requires_matching_embedded_provenance(self) -> None:
        source = self.root / "versioned"
        source.mkdir()
        token_path = source / "actual.npz"
        manifest_path = source / "manifest.jsonl"
        for embedded in (
            {"sample_id": "other", "build_id": "build1", "token_dict_sha256": self.codebook_sha256},
            {"sample_id": "actual", "build_id": "other", "token_dict_sha256": self.codebook_sha256},
            {"sample_id": "actual", "build_id": "build1", "token_dict_sha256": "wrong"},
            {"sample_id": None, "build_id": "build1", "token_dict_sha256": self.codebook_sha256},
        ):
            with self.subTest(embedded=embedded):
                save_token_sequence(self._make_valid_tokens(), token_path, **embedded)
                manifest_path.write_text(json.dumps({
                    "schema_version": 3, "sample_id": "actual", "build_id": "build1",
                    "status": "accepted", "tokens_path": str(token_path),
                    "token_dictionary_sha256": self.codebook_sha256,
                    "tokens_sha256": hashlib.sha256(token_path.read_bytes()).hexdigest(),
                }) + "\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    prepare_tokens_main([
                        "--tokens-dir", str(source), "--token-dict-dir", str(self.token_dict_dir),
                        "--target-dir", str(self.root / "versioned_output"),
                    ])

    def test_stroke5_manifest_resolves_stroke5_path_not_tokens_path(self) -> None:
        source = self.root / "stroke5"
        source.mkdir()
        stroke_path = source / "actual.npz"
        np.savez_compressed(stroke_path, stroke5=np.asarray([[0.1, 0.1, 1, 0, 0]], dtype=np.float32))
        (source / "manifest.jsonl").write_text(json.dumps({
            "schema_version": 3, "sample_id": "original_id", "status": "accepted",
            "build_id": "stroke_build", "token_dictionary_sha256": "original_dictionary",
            "stroke5_path": str(stroke_path), "tokens_path": str(source / "nonexistent.npz"),
        }) + "\n", encoding="utf-8")
        target = self.root / "stroke_output"
        prepare_tokens_main([
            "--source-dir", str(source), "--token-dict-dir", str(self.token_dict_dir),
            "--target-dir", str(target), "--n-chunks", "1", "--train-frac", "1",
            "--valid-frac", "0", "--test-frac", "0",
        ])
        self.assertEqual(StrokeSequenceDataset(target, split="train")[0]["sample_id"], "original_id")
        with np.load(target / "meta.npz", allow_pickle=False) as meta:
            self.assertEqual(meta["dictionary_fingerprint"].item(), self.codebook_sha256)

    def test_legacy_single_array_token_manifest_still_loads(self) -> None:
        source = self.root / "legacy_tokens"
        source.mkdir()
        np.savez_compressed(source / "old.npz", self._make_valid_tokens().astype(np.uint16))
        (source / "manifest.jsonl").write_text(
            json.dumps({"sample_id": "old", "status": "accepted"}) + "\n", encoding="utf-8",
        )
        target = self.root / "legacy_output"
        prepare_tokens_main([
            "--tokens-dir", str(source), "--token-dict-dir", str(self.token_dict_dir),
            "--target-dir", str(target), "--n-chunks", "1", "--train-frac", "1",
            "--valid-frac", "0", "--test-frac", "0",
        ])
        self.assertEqual(StrokeSequenceDataset(target, split="train")[0]["sample_id"], "old")

    def test_repeated_build_id_does_not_touch_published_chunks(self) -> None:
        source = self.root / "collision_tokens"
        source.mkdir()
        path = source / "a.npz"
        save_token_sequence(self._make_valid_tokens(), path, build_id="fixed",
                            token_dict_sha256=self.codebook_sha256, sample_id="a")
        (source / "manifest.jsonl").write_text(json.dumps({
            "sample_id": "a", "status": "accepted", "build_id": "fixed",
            "tokens_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }) + "\n", encoding="utf-8")
        target = self.root / "collision_output"
        args = [
            "--tokens-dir", str(source), "--token-dict-dir", str(self.token_dict_dir),
            "--target-dir", str(target), "--n-chunks", "1", "--train-frac", "1",
            "--valid-frac", "0", "--test-frac", "0",
        ]
        prepare_tokens_main(args)
        chunk = StrokeSequenceDataset(target, split="train").files[0]
        chunk_before = chunk.read_bytes()
        meta_before = (target / "meta.npz").read_bytes()
        with self.assertRaisesRegex(ValueError, "already published"):
            prepare_tokens_main(args)
        self.assertEqual(chunk.read_bytes(), chunk_before)
        self.assertEqual((target / "meta.npz").read_bytes(), meta_before)

    def test_report_publish_failure_cannot_expose_dataset(self) -> None:
        source = self.root / "copy_tokens"
        source.mkdir()
        save_token_sequence(self._make_valid_tokens(), source / "a.npz", sample_id="a")
        (source / "manifest.jsonl").write_text(
            json.dumps({"sample_id": "a", "status": "accepted"}) + "\n", encoding="utf-8",
        )
        target = self.root / "copy_output"
        real_write = Path.write_text

        def fail_report_write(path, *args, **kwargs):
            if path.name == "preparation_report.json":
                real_write(path, "{partial report", encoding="utf-8")
                raise OSError("report publish failed")
            return real_write(path, *args, **kwargs)

        with patch.object(Path, "write_text", new=fail_report_write):
            with self.assertRaisesRegex(OSError, "report publish failed"):
                prepare_tokens_main([
                    "--tokens-dir", str(source), "--token-dict-dir", str(self.token_dict_dir),
                    "--target-dir", str(target), "--n-chunks", "1", "--train-frac", "1",
                    "--valid-frac", "0", "--test-frac", "0",
                ])
        self.assertFalse((target / "meta.npz").exists())
        self.assertFalse(list(target.glob("*.npz")))
        self.assertFalse(list((target / "versions").iterdir()))

    def test_same_build_can_publish_after_failed_metadata_swap_and_interruption(self) -> None:
        target = self.root / "retry_output"

        def make_args(build_id: str) -> list[str]:
            source = self.root / build_id
            source.mkdir()
            sample_id = f"sample_{build_id}"
            save_token_sequence(
                self._make_valid_tokens(), source / f"{sample_id}.npz",
                build_id=build_id, sample_id=sample_id,
                token_dict_sha256=self.codebook_sha256,
            )
            (source / "manifest.jsonl").write_text(
                json.dumps({
                    "sample_id": sample_id, "build_id": build_id,
                    "status": "accepted",
                }) + "\n",
                encoding="utf-8",
            )
            return [
                "--tokens-dir", str(source),
                "--token-dict-dir", str(self.token_dict_dir),
                "--target-dir", str(target), "--n-chunks", "1",
                "--train-frac", "1", "--valid-frac", "0", "--test-frac", "0",
                "--build-id", build_id,
            ]

        prepare_tokens_main(make_args("first"))
        old_meta = (target / "meta.npz").read_bytes()
        retry_args = make_args("interrupted")
        version = target / "versions" / "interrupted"
        interrupted_version = self.root / "interrupted_snapshot"
        real_replace = os.replace

        def fail_active_swap(src, dst):
            if Path(dst) == target / "meta.npz":
                # Save the on-disk state a process exit at this point leaves behind.
                shutil.copytree(version, interrupted_version)
                raise OSError("metadata swap failed")
            return real_replace(src, dst)

        with patch(
            "prep_data.prepare_sketchformer_tokens.os.replace",
            side_effect=fail_active_swap,
        ):
            with self.assertRaisesRegex(OSError, "metadata swap failed"):
                prepare_tokens_main(retry_args)
        self.assertEqual((target / "meta.npz").read_bytes(), old_meta)
        self.assertFalse(version.exists())
        self.assertEqual(
            StrokeSequenceDataset(target, split="train")[0]["sample_id"],
            "sample_first",
        )

        shutil.copytree(interrupted_version, version)
        with self.assertRaisesRegex(RuntimeError, "not published or build was interrupted"):
            StrokeSequenceDataset(target, split="train", metadata_file="versions/interrupted/meta.npz")
        prepare_tokens_main(retry_args)
        self.assertEqual(
            StrokeSequenceDataset(target, split="train")[0]["sample_id"],
            "sample_interrupted",
        )
        self.assertEqual(
            StrokeSequenceDataset(
                target, split="train", metadata_file="versions/first/meta.npz",
            )[0]["sample_id"],
            "sample_first",
        )

    def test_unpublished_legacy_alias_is_never_overwritten(self) -> None:
        source = self.root / "alias_tokens"
        source.mkdir()
        save_token_sequence(self._make_valid_tokens(), source / "a.npz", sample_id="a")
        (source / "manifest.jsonl").write_text(
            json.dumps({"sample_id": "a", "status": "accepted"}) + "\n", encoding="utf-8",
        )
        target = self.root / "alias_output"
        target.mkdir()
        legacy_alias = target / "valid.npz"
        legacy_alias.write_bytes(b"user-owned")
        with self.assertRaisesRegex(FileExistsError, "Unpublished output exists"):
            prepare_tokens_main([
                "--tokens-dir", str(source), "--token-dict-dir", str(self.token_dict_dir),
                "--target-dir", str(target), "--n-chunks", "1", "--train-frac", "1",
                "--valid-frac", "0", "--test-frac", "0",
            ])
        self.assertEqual(legacy_alias.read_bytes(), b"user-owned")

    def test_versioned_manifest_cannot_select_artifact_outside_input_root(self) -> None:
        source = self.root / "bounded_input"
        source.mkdir()
        outside = self.root / "outside.npz"
        save_token_sequence(
            self._make_valid_tokens(), outside, build_id="build1",
            token_dict_sha256=self.codebook_sha256, sample_id="outside",
        )
        alias = source / "outside.npz"
        alias.symlink_to(outside)
        manifest = source / "manifest.jsonl"
        for artifact in (outside, alias):
            with self.subTest(artifact=artifact):
                manifest.write_text(json.dumps({
                    "schema_version": 3, "sample_id": "outside", "status": "accepted",
                    "build_id": "build1", "token_dictionary_sha256": self.codebook_sha256,
                    "tokens_path": str(artifact),
                    "tokens_sha256": hashlib.sha256(outside.read_bytes()).hexdigest(),
                }), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "resolves outside input root"):
                    prepare_tokens_main([
                        "--tokens-dir", str(source), "--token-dict-dir", str(self.token_dict_dir),
                        "--target-dir", str(self.root / "bounded_output"),
                    ])

    def test_accepted_sample_ids_cannot_select_hard_links_to_one_file(self) -> None:
        source = self.root / "duplicate_artifacts"
        source.mkdir()
        actual = source / "a.npz"
        np.savez_compressed(actual, self._make_valid_tokens())
        alias = source / "b.npz"
        os.link(actual, alias)
        (source / "manifest.jsonl").write_text(
            "\n".join(json.dumps({"sample_id": sid, "status": "accepted"}) for sid in ("a", "b")),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "resolve to the same artifact"):
            prepare_tokens_main([
                "--tokens-dir", str(source), "--token-dict-dir", str(self.token_dict_dir),
                "--target-dir", str(self.root / "duplicate_artifacts_output"),
            ])

    def test_build_id_is_not_sanitized_or_trimmed(self) -> None:
        source = self.root / "invalid_build_input"
        source.mkdir()
        np.savez_compressed(source / "a.npz", self._make_valid_tokens())
        manifest = source / "manifest.jsonl"
        entry = {"sample_id": "a", "status": "accepted"}
        args = [
            "--tokens-dir", str(source), "--token-dict-dir", str(self.token_dict_dir),
            "--target-dir", str(self.root / "invalid_build_output"),
        ]
        for build_id in ("../escape", ".", "..", " padded "):
            with self.subTest(build_id=build_id):
                manifest.write_text(json.dumps(entry), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Invalid build ID"):
                    prepare_tokens_main([*args, "--build-id", build_id])
                manifest.write_text(json.dumps({**entry, "build_id": build_id}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Invalid build ID"):
                    prepare_tokens_main(args)

    def test_obsolete_manifest_and_flat_dataset_require_a_fresh_output(self) -> None:
        source = self.root / "old_schema_input"
        source.mkdir()
        artifact = source / "a.npz"
        save_token_sequence(
            self._make_valid_tokens(), artifact, build_id="run", sample_id="a",
            token_dict_sha256=self.codebook_sha256,
        )
        manifest = source / "manifest.jsonl"
        target = self.root / "old_schema_output"
        args = [
            "--tokens-dir", str(source), "--token-dict-dir", str(self.token_dict_dir),
            "--target-dir", str(target),
        ]
        entry = {
            "sample_id": "a", "status": "accepted", "build_id": "run",
            "tokens_path": str(artifact), "token_dictionary_sha256": self.codebook_sha256,
            "tokens_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        }
        manifest.write_text(json.dumps({**entry, "schema_version": 2}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "rerun preprocessing at a fresh output path"):
            prepare_tokens_main(args)
        manifest.write_text(json.dumps({**entry, "schema_version": 3}), encoding="utf-8")
        active_meta = target / "meta.npz"
        np.savez(active_meta, schema_version=2, build_id="old", format="tok_dict", is_published=True)
        before = active_meta.read_bytes()
        with self.assertRaisesRegex(ValueError, "rebuild it at a fresh --target-dir"):
            prepare_tokens_main(args)
        self.assertEqual(active_meta.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
