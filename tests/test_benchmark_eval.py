"""CPU regressions for the complete benchmark-to-diagnostics workflow."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml
from safetensors.torch import load_file, save_file

from builders import build_model
from evals.benchmark_common import dataset_digest, decoder_layout, length_bucket, select_comparison_samples
from evals.benchmark_eval import _load_model_checkpoint
from evals.benchmark_manifest import annotate_sample
from evals.failure_analysis import analyze_tf_fr_gap
from evals.long_sequence_eval import evaluate
from scripts.sketchformer.config import compose_training_config
from tests.dataset_fixture import write_token_build

ROOT = Path(__file__).resolve().parents[1]


class BenchmarkIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.sequences = [[0, 1, 5, 0], [6, 2, 1, 5, 7], [6, 3, 4, 5, 7]]
        codebook = np.array(
            [[0.1, 0], [0, 0.1], [-0.1, 0], [0, -0.1]], dtype=np.float32
        )
        self.codebook = self.root / "codebook.npy"
        np.save(self.codebook, codebook)
        self.codebook_sha256 = hashlib.sha256(self.codebook.read_bytes()).hexdigest()
        self.layout = decoder_layout(4)
        self.write_data(self.sequences)
        config = compose_training_config("configs/train.yaml", experiment="smoke_test")
        config["experiment"].pop("overrides", None)
        config["data"]["dataset"]["root"] = str(self.data)
        config["data"]["sequence"].update(max_length=16, target_max_length=16)
        config["data"]["batching"].update(num_workers=0, persistent_workers=False)
        tokens = dict(
            **self.layout,
            codebook_dir=None,
            codebook_path=str(self.codebook),
        )
        config["data"]["format"]["token_dictionary"] = tokens
        config["model"]["input"].update(max_seq_len=16, token_dictionary=tokens)
        config["model"]["embedding"]["positional_encoding"]["max_length"] = 16
        config["model"]["architecture"].update(
            d_model=16,
            latent_dim=16,
            pool_hidden_dim=16,
            num_encoder_layers=1,
            num_decoder_layers=1,
            num_heads=2,
            dim_feedforward=32,
            dropout=0.0,
        )
        self.config = self.root / "config.yaml"
        self.config.write_text(yaml.safe_dump(config))
        self.checkpoint = self.root / "model.safetensors"
        torch.manual_seed(42)
        save_file(build_model(config["model"]).state_dict(), str(self.checkpoint))
        self.out = self.root / "results"

    def write_data(self, sequences):
        build_id = "first" if not (self.data / "meta.npz").is_file() else "replacement"
        write_token_build(
            self.data, build_id,
            valid=[(f"sample-{i}", sequence) for i, sequence in enumerate(sequences)],
            dictionary_fingerprint=self.codebook_sha256,
            token_layout=self.layout,
        )

    def run_benchmark(self, name, *extra, success=True):
        env = dict(os.environ)
        env.update(
            PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
        )
        command = [
            sys.executable,
            "-B",
            "evals/benchmark_eval.py",
            "--config",
            str(self.config),
            "--checkpoint",
            str(self.checkpoint),
            "--device",
            "cpu",
            "--seed",
            "0",
            "--max-generation-length",
            "8",
            "--num-plots",
            "2",
            "--save-predictions",
            "--save-latents",
            "--output-dir",
            str(self.out),
            "--run-name",
            name,
            *extra,
        ]
        result = subprocess.run(
            command, cwd=ROOT, env=env, text=True, capture_output=True, timeout=60
        )
        if success:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
        return result

    def test_real_model_both_modes_gap_latents_and_frozen_selection(self):
        self.run_benchmark("baseline")
        report_path = self.out / "baseline_report.json"
        report = json.loads(report_path.read_text())
        self.assertEqual(report["provenance"]["seed"], 0)
        self.assertFalse(report["provenance"]["checkpoint_load"]["missing_keys"])
        self.assertIn("dataset_sha256", report["provenance"])
        self.assertEqual(report["teacher_forced"]["metrics"]["valid/valid_tokens"], 11)
        self.assertAlmostEqual(
            report["teacher_forced"]["per_bucket"]["short"]["tf_token_perplexity"],
            np.exp(report["teacher_forced"]["per_bucket"]["short"]["tf_token_loss"]),
        )
        self.assertIn("fr_exact_match", report["free_running"]["per_bucket"]["short"])
        tf_records = [
            json.loads(line)
            for line in (self.out / report["teacher_forced"]["per_sample_path"])
            .read_text()
            .splitlines()
        ]
        self.assertEqual([r["target_length"] for r in tf_records], [4, 5, 5])
        self.assertEqual(
            {r["sample_id"] for r in tf_records}, {"sample-0", "sample-1", "sample-2"}
        )
        gap = analyze_tf_fr_gap(
            report_path, self.out / "baseline_per_sample.jsonl", self.out / "analysis"
        )
        self.assertTrue(gap["per_sample_gap_available"])
        for row in gap["per_sample_records"]:
            self.assertAlmostEqual(
                row["accuracy_gap_tf_minus_fr"],
                row["tf_token_accuracy"] - row["token_accuracy"],
            )
        self.assertEqual(
            gap["worst_20_samples"],
            sorted(
                gap["per_sample_records"],
                key=lambda r: (-r["accuracy_gap_tf_minus_fr"], r["sample_id"]),
            ),
        )
        with np.load(self.out / "baseline_latents.npz") as latents:
            self.assertEqual(latents["embeddings"].shape, (3, 16))
            self.assertEqual(
                latents["sample_ids"].tolist(), [r["sample_id"] for r in tf_records]
            )
        manifest_path = self.out / "baseline_comparison_manifest.json"
        self.run_benchmark("candidate", "--comparison-manifest", str(manifest_path))
        baseline_selection = json.loads(manifest_path.read_text())["samples"]
        candidate_selection = json.loads(
            (self.out / "candidate_comparison_manifest.json").read_text()
        )["samples"]
        self.assertEqual(baseline_selection, candidate_selection)
        original = report_path.read_bytes()
        result = self.run_benchmark("baseline", success=False)
        self.assertIn("already exist", result.stderr)
        self.assertEqual(report_path.read_bytes(), original)

    def test_versioned_producer_evidence_is_bound_to_published_rows_and_plots(self):
        labelled_checkpoint = self.root / "labelled.safetensors"
        save_file(
            load_file(str(self.checkpoint)),
            str(labelled_checkpoint),
            metadata={
                "source_tf_checkpoint_sha256": hashlib.sha256(b"TF fixture").hexdigest(),
                "original_token_dict_sha256": hashlib.sha256(b"dict fixture").hexdigest(),
                "codebook_sha256": self.codebook_sha256,
                "token_layout_json": json.dumps(self.layout),
            },
        )
        self.run_benchmark("selection")
        frozen = self.out / "selection_comparison_manifest.json"
        self.run_benchmark(
            "audited", "--checkpoint", str(labelled_checkpoint), "--seed", "3",
            "--comparison-manifest", str(frozen),
        )
        report_path = self.out / "audited_report.json"
        audit_path = self.out / "audit.json"
        report_bytes = report_path.read_bytes()
        report = json.loads(report_bytes)
        provenance = report["provenance"]
        self.assertEqual(provenance["dataset_build_id"], "first")
        self.assertEqual(provenance["dataset_dictionary_fingerprint"], self.codebook_sha256)
        self.assertEqual(provenance["seed"], 3)
        self.assertEqual(provenance["selection_seed"], 0)
        chunk = self.data / "versions/first/valid.npz"
        self.assertEqual(provenance["dataset_files"], {
            "versions/first/valid.npz": hashlib.sha256(chunk.read_bytes()).hexdigest(),
        })
        # A newer active publication must not affect the evaluation of the old build.
        self.write_data([[6, 4, 4, 5, 7]])
        audit = evaluate(report_path, self.codebook, output_path=audit_path)
        self.assertEqual(audit["status"], "insufficient")
        self.assertEqual(audit["bins"]["1-200"]["sample_count"], 3)
        self.assertEqual(len(audit["bins"]["1-200"]["comparison_plots"]), 2)
        audit_path.unlink()

        tf = report["teacher_forced"]
        fr = report["free_running"]
        paths = [self.out / mode["per_sample_path"] for mode in (tf, fr)]
        originals = [path.read_bytes() for path in paths]
        for path, data in zip(paths, reversed(originals), strict=True):
            path.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "artifact hash mismatch"):
            evaluate(report_path, self.codebook, output_path=audit_path)

        for key in ("source_index", "target_sha256"):
            for mode, path, data in zip((tf, fr), paths, originals, strict=True):
                rows = [json.loads(line) for line in data.splitlines()]
                rows[0][key], rows[1][key] = rows[1][key], rows[0][key]
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                mode["per_sample_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            report_path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "does not match the registered split row"):
                evaluate(report_path, self.codebook, output_path=audit_path)
        for path, data in zip(paths, originals, strict=True):
            path.write_bytes(data)
        report_path.write_bytes(report_bytes)

        plot_paths = [self.out / entry["path"] for entry in fr["comparison_plots"]]
        plots = [path.read_bytes() for path in plot_paths]
        self.assertNotEqual(*plots)
        for path, data in zip(plot_paths, reversed(plots), strict=True):
            path.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "artifact hash mismatch"):
            evaluate(report_path, self.codebook, output_path=audit_path)

        for entry, path in zip(fr["comparison_plots"], plot_paths, strict=True):
            entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        tf["per_sample_sha256"], fr["per_sample_sha256"] = (
            hashlib.sha256(data).hexdigest() for data in originals
        )
        report_path.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "PNG sample identity mismatch"):
            evaluate(report_path, self.codebook, output_path=audit_path)

        wrong_codebook = self.root / "wrong_codebook.npy"
        np.save(wrong_codebook, np.ones((4, 2), dtype=np.float32))
        result = self.run_benchmark("wrong", "--codebook-path", str(wrong_codebook), success=False)
        self.assertIn("dataset dictionary fingerprint differs", result.stderr)
        self.assertFalse((self.out / "wrong_report.json").exists())

        # Even a report with a coherent set of alternative file digests cannot
        # relabel the published dataset's dictionary.
        wrong_hash = hashlib.sha256(wrong_codebook.read_bytes()).hexdigest()
        wrong_checkpoint = self.root / "wrong.safetensors"
        wrong_checkpoint.write_bytes(labelled_checkpoint.read_bytes().replace(
            self.codebook_sha256.encode(), wrong_hash.encode()
        ))
        provenance.update(
            checkpoint=str(wrong_checkpoint),
            checkpoint_sha256=hashlib.sha256(wrong_checkpoint.read_bytes()).hexdigest(),
            codebook_sha256=wrong_hash,
            dataset_dictionary_fingerprint=wrong_hash,
        )
        provenance["dataset_sha256"] = dataset_digest(provenance)
        report_path.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "dataset dictionary fingerprint differs"):
            evaluate(report_path, wrong_codebook, output_path=audit_path)
        self.assertFalse(audit_path.exists())

    def test_overlong_sample_is_rejected_before_creating_report(self):
        self.write_data([[6] + [1] * 16 + [7]])
        result = self.run_benchmark("overlong", success=False)
        self.assertIn("truncation is disabled", result.stderr)
        self.assertIn("sample-0", result.stderr)
        self.assertFalse((self.out / "overlong_report.json").exists())

    def test_incomplete_checkpoint_is_not_silently_accepted(self):
        model = torch.nn.Linear(2, 2)
        path = self.root / "partial.safetensors"
        save_file({"weight": model.weight.detach()}, str(path))
        with self.assertRaises(RuntimeError):
            _load_model_checkpoint(path, model)
        audit = _load_model_checkpoint(path, model, strict=False)
        self.assertEqual(audit["missing_keys"], ["bias"])


class BenchmarkSelectionTest(unittest.TestCase):
    def test_stratified_selection_is_stable_under_loader_reordering(self):
        records = [
            dict(sample_id=f"short-{i}", target_length=100, length_bucket="short")
            for i in range(60)
        ]
        records += [
            dict(sample_id="extended-0", target_length=3000, length_bucket="2049_4096")
        ]
        selected = select_comparison_samples(records, 50, 0)
        self.assertIn("extended-0", {r["sample_id"] for r in selected})
        self.assertEqual(len(selected), 50)
        self.assertEqual(
            selected, select_comparison_samples(list(reversed(records)), 50, 0)
        )
        self.assertNotEqual(selected, select_comparison_samples(records, 50, 1))

    def test_manifest_and_runtime_share_boundary_lengths(self):
        for size in (512, 513, 1024, 1025, 2048, 2049, 4096):
            tokens = [1002] + [1] * (size - 2) + [1003, 0, 0]
            record = annotate_sample("sample", "valid", tokens)
            self.assertEqual(record["sequence_length"], size)
            self.assertEqual(record["length_bucket"], length_bucket(size))

    def test_duplicate_ids_are_rejected(self):
        row = dict(sample_id="duplicate", target_length=100, length_bucket="short")
        with self.assertRaises(ValueError):
            select_comparison_samples([row, row], 2, 42)


if __name__ == "__main__":
    unittest.main()
