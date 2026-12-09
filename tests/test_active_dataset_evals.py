"""Evaluation must read the active published build, not stale chunk aliases."""

from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from dataloaders import StrokeSequenceDataModule, StrokeSequenceDataset
from evals import benchmark_manifest
from evals.benchmark_manifest import build_manifest
from evals.failure_analysis import analyze_codebook
from integrations.original_sketchformer import launcher
from metrics.sketchformer.reconstruction import load_reconstruction_render_metadata
from scripts.sketchformer.evaluate import _discover_preprocessing_manifest
from tests.dataset_fixture import activate_token_build, write_token_build


def _write_complete_build(root: Path, build_id: str, **kwargs) -> Path:
    return write_token_build(
        root, build_id,
        train=[(f"{build_id}-train", [1002, 2, 1003])],
        valid=[(f"{build_id}-valid", [1002, 2, 1003])],
        test=[(f"{build_id}-test", [1002, 2, 1003])],
        **kwargs,
    )


class ActiveDatasetEvalsTest(unittest.TestCase):
    def test_benchmark_and_codebook_ignore_old_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_token_build(root, "old", train=[("old", [1002, 1, 1, 1003])])
            _write_complete_build(root, "new")
            np.savez(root / "train_000.npz", x=[[1002, 1, 1003]], sample_ids=["flat"])
            codebook = root / "codebook.npy"
            np.save(codebook, np.zeros((2, 2), dtype=np.float32))

            records = build_manifest(root, "train")
            self.assertEqual([record["sample_id"] for record in records], ["new-train"])
            self.assertEqual(records[0]["source_file"], "versions/new/train_000.npz")
            usage = analyze_codebook(codebook, root, "train")
            self.assertEqual(usage["total_motion_tokens"], 1)
            self.assertEqual(usage["top_10_entries"][0], {"entry": 1, "count": 1})

    def test_published_readers_require_complete_registry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_complete_build(root, "active")
            np.savez(root / "valid.npz", x=[[1002, 1, 1003]], y=[0])
            codebook = root / "codebook.npy"
            np.save(codebook, np.zeros((2, 2), dtype=np.float32))
            with np.load(root / "meta.npz") as active:
                fields = {key: active[key] for key in active.files if key != "valid_chunks"}
            np.savez(root / "meta.npz", **fields)

            for read_train in (
                lambda: StrokeSequenceDataset(root, split="train", format_type="tok_dict"),
                lambda: build_manifest(root, "train"),
                lambda: analyze_codebook(codebook, root, "train"),
            ):
                with self.assertRaisesRegex(ValueError, "Missing valid_chunks in published metadata"):
                    read_train()

    def test_evaluators_fail_on_corrupt_active_sample_identity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            version = _write_complete_build(root, "active")
            np.savez(
                version / "train_000.npz",
                x=[[1002, 2, 1003]], y=[0], sample_ids=["unexpected"],
            )
            codebook = root / "codebook.npy"
            np.save(codebook, np.zeros((2, 2), dtype=np.float32))

            with self.assertRaisesRegex(ValueError, "Sample IDs mismatch"):
                build_manifest(root, "train")
            with self.assertRaisesRegex(ValueError, "Sample IDs mismatch"):
                analyze_codebook(codebook, root, "train")

    def test_metadata_free_readers_only_use_legacy_flat_names(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            chunk = root / "train_000.npz"
            np.savez(chunk, x=[[1002, 1, 1003]], sample_ids=["legacy"])
            (root / "train_000_interrupted.npz").write_text("not a chunk", encoding="utf-8")
            (root / "valid_interrupted.npz").write_text("not a chunk", encoding="utf-8")
            codebook = root / "codebook.npy"
            np.save(codebook, np.zeros((2, 2), dtype=np.float32))

            self.assertEqual(build_manifest(root, "train")[0]["sample_id"], "legacy")
            self.assertEqual(analyze_codebook(codebook, root, "train")["total_motion_tokens"], 1)
            with self.assertRaises(FileNotFoundError):
                build_manifest(root, "valid", valid_file="valid_interrupted.npz")
            chunk.unlink()
            with self.assertRaises(FileNotFoundError):
                build_manifest(root, "train")
            with self.assertRaises(FileNotFoundError):
                analyze_codebook(codebook, root, "train")

    def test_first_build_cannot_be_selected_before_activation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_complete_build(root, "pending", activate=False)
            np.savez(root / "train_000.npz", x=[[1002, 1, 1003]], sample_ids=["flat"])
            with self.assertRaisesRegex(RuntimeError, "not published"):
                build_manifest(root, "train")
            archived = "versions/pending/meta.npz"
            with self.assertRaisesRegex(RuntimeError, "has not been activated"):
                StrokeSequenceDataset(root, split="train", metadata_file=archived)
            activate_token_build(root, "pending")
            dataset = StrokeSequenceDataset(root, split="train", metadata_file=archived)
            self.assertEqual(dataset[0]["sample_id"], "pending-train")

    def test_multisplit_benchmark_stays_on_one_publication(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_complete_build(root, "first")
            _write_complete_build(root, "second", activate=False)
            output = root / "benchmark.jsonl"
            args = argparse.Namespace(
                dataset_root=str(root), splits=["train", "valid", "test"],
                output=str(output), summary_output=str(root / "summary.json"),
                sep_token_id=1001, eos_token_id=1003, sos_token_id=1002, pad_token_id=0,
            )
            annotate = benchmark_manifest.annotate_sample

            def annotate_then_publish(**kwargs):
                if kwargs["split"] == "train":
                    activate_token_build(root, "second")
                return annotate(**kwargs)

            with (
                mock.patch.object(benchmark_manifest, "parse_args", return_value=args),
                mock.patch.object(benchmark_manifest, "annotate_sample", side_effect=annotate_then_publish),
            ):
                benchmark_manifest.main()

            records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(
                [record["sample_id"] for record in records],
                ["first-train", "first-valid", "first-test"],
            )
            self.assertEqual(build_manifest(root, "test")[0]["sample_id"], "second-test")

    def test_datamodule_and_plots_stay_on_one_publication(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset"
            first_manifest = root / "first.json"
            second_manifest = root / "second.jsonl"
            first_manifest.write_text("[]", encoding="utf-8")
            second_manifest.touch()
            first = _write_complete_build(dataset, "first", manifest=first_manifest)
            _write_complete_build(dataset, "second", manifest=second_manifest, activate=False)
            config = {
                "dataset": {"root": str(dataset)},
                "format": {"type": "tok_dict", "token_dictionary": {
                    "sos_token_id": 1002, "sep_token_id": 1001, "eos_token_id": 1003,
                }},
                "sequence": {"max_length": 8},
            }
            datamodule = StrokeSequenceDataModule(config)
            make_dataset = datamodule._make_dataset

            def make_dataset_then_publish(split):
                result = make_dataset(split)
                if split == "train":
                    activate_token_build(dataset, "second")
                return result

            with mock.patch.object(datamodule, "_make_dataset", side_effect=make_dataset_then_publish):
                datamodule.setup("fit")
            datamodule.setup("test")
            self.assertEqual(datamodule.train_dataset[0]["sample_id"], "first-train")
            self.assertEqual(datamodule.valid_dataset[0]["sample_id"], "first-valid")
            self.assertEqual(datamodule.test_dataset[0]["sample_id"], "first-test")

            self.assertEqual(
                _discover_preprocessing_manifest({"data": config}, None, snapshot=datamodule.dataset_snapshot),
                first_manifest,
            )
            self.assertEqual(_discover_preprocessing_manifest({"data": config}, None), second_manifest)
            config["dataset"]["metadata_file"] = "versions/first/meta.npz"
            self.assertEqual(_discover_preprocessing_manifest({"data": config}, None), first_manifest)
            (first / "preparation_report.json").write_text(
                json.dumps({"build_id": "wrong", "manifest_path": str(second_manifest)}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "differs from the dataset snapshot"):
                _discover_preprocessing_manifest({"data": config}, None)

    def test_plots_read_json_array_and_json_lines(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            record = {
                "sample_id": "drawing",
                "status": "accepted",
                "transform": {
                    "canvas_height": 32, "canvas_width": 64,
                    "start_x": 0.0, "start_y": 0.0, "bbox_x": 0.0, "bbox_y": 0.0,
                    "bbox_width": 6.0, "bbox_height": 6.0,
                    "scale": 10.0, "normalization_extent": 1.0,
                },
            }
            for filename, contents in (
                ("manifest.json", json.dumps([record], indent=2)),
                ("manifest.jsonl", "\n" + json.dumps(record) + "\n"),
            ):
                path = root / filename
                path.write_text(contents, encoding="utf-8")
                metadata = load_reconstruction_render_metadata(path)
                self.assertEqual(metadata["drawing"].canvas_transform.canvas_width, 64)

    def test_original_launcher_does_not_handoff_native_registry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            native = root / "native"
            _write_complete_build(native, "active")
            legacy = root / launcher.DEFAULT_DATASET
            legacy.mkdir(parents=True)
            np.savez(legacy / "meta.npz", n_classes=1)
            parser = launcher.build_parser()
            with mock.patch.object(launcher, "PROJECT_ROOT", root):
                for command in ("finetune-continuous", "evaluate-reconstruction"):
                    for dataset in ("native", "/workspace/native/versions/active"):
                        args = parser.parse_args(["--dry-run", command, "--dataset", dataset])
                        with self.assertRaisesRegex(ValueError, "cannot use the native dataset"):
                            args.func(args)
                    with mock.patch.object(launcher, "run_or_print", return_value=0) as handoff:
                        args = parser.parse_args(["--dry-run", command])
                        args.func(args)
                    argv = handoff.call_args.args[0]
                    self.assertEqual(argv[argv.index("--dataset") + 1], f"/workspace/{launcher.DEFAULT_DATASET}")


if __name__ == "__main__":
    unittest.main()
