"""Tests for TF-to-PyTorch conversion fidelity analysis."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evals.conversion_fidelity import compute_parity_metrics, evaluate_logits_files


class TestConversionFidelity(unittest.TestCase):
    def test_identical_logits_pass(self):
        # 4 samples, 10 positions, vocab size 100
        logits = np.random.default_rng(42).standard_normal((4, 10, 100), dtype=np.float32)
        res = compute_parity_metrics(logits, logits)

        self.assertEqual(res["status"], "PASS")
        self.assertAlmostEqual(
            res["metrics"]["global_cosine_similarity"], 1.0, places=4
        )
        self.assertAlmostEqual(res["metrics"]["argmax_agreement"], 1.0, places=4)
        self.assertAlmostEqual(res["metrics"]["max_absolute_difference"], 0.0, places=4)
        self.assertEqual(res["num_positions_evaluated"], 40)
        self.assertEqual(res["vocab_size"], 100)

    def test_slightly_perturbed_logits_within_tolerance(self):
        # Small floating-point noise typical of cross-framework differences
        rng = np.random.default_rng(42)
        reference = rng.standard_normal((2, 5, 50), dtype=np.float32)
        noise = rng.standard_normal((2, 5, 50), dtype=np.float32) * 1e-4
        candidate = reference + noise

        res = compute_parity_metrics(
            candidate, reference, min_cosine=0.999, min_agreement=0.99
        )
        self.assertEqual(res["status"], "PASS")
        self.assertGreaterEqual(res["metrics"]["global_cosine_similarity"], 0.999)
        self.assertGreaterEqual(res["metrics"]["argmax_agreement"], 0.99)

    def test_dissimilar_logits_fail(self):
        rng = np.random.default_rng(42)
        ref = rng.standard_normal((4, 10, 50), dtype=np.float32)
        cand = rng.standard_normal((4, 10, 50), dtype=np.float32)

        res = compute_parity_metrics(cand, ref, min_cosine=0.999, min_agreement=0.99)
        self.assertEqual(res["status"], "FAIL")
        self.assertFalse(res["thresholds"]["cosine_passed"])
        self.assertFalse(res["thresholds"]["agreement_passed"])

    def test_shape_mismatch_raises(self):
        a = np.zeros((2, 5, 10), dtype=np.float32)
        b = np.zeros((2, 6, 10), dtype=np.float32)
        with self.assertRaises(ValueError):
            compute_parity_metrics(a, b)

    def test_invalid_thresholds_rejected(self):
        logits = np.asarray([[0, 2]], dtype=np.float32)
        for keyword, value in (("min_cosine", np.nan), ("min_agreement", -np.inf),
                               ("max_abs_diff", np.inf), ("max_abs_diff", -0.01)):
            with self.subTest(keyword=keyword, value=value):
                with self.assertRaisesRegex(ValueError, keyword):
                    compute_parity_metrics(logits, logits, **{keyword: value})

    def test_large_finite_logits_keep_difference_metrics_finite(self):
        near_limit = np.finfo(np.float32).max
        ref = np.asarray([[near_limit, 0]], dtype=np.float32)
        cand = np.asarray([[-near_limit, 0]], dtype=np.float32)
        report = compute_parity_metrics(cand, ref, max_abs_diff=0.01)
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["metrics"]["max_absolute_difference"], 2 * float(near_limit))
        self.assertTrue(np.isfinite(report["metrics"]["rms_difference"]))

    def test_evaluate_logits_files_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            ref_path = tmp_path / "ref.npz"
            cand_path = tmp_path / "cand.npz"
            out_dir = tmp_path / "output"

            data = np.random.default_rng(42).standard_normal((2, 4, 30), dtype=np.float32)
            np.savez(
                ref_path, logits=data, valid_mask=np.ones(data.shape[:-1], dtype=bool)
            )
            np.savez(
                cand_path, logits=data, valid_mask=np.ones(data.shape[:-1], dtype=bool)
            )

            report = evaluate_logits_files(cand_path, ref_path, output_dir=out_dir)
            self.assertEqual(report["status"], "UNVERIFIED")
            self.assertEqual(report["numeric_status"], "PASS")
            self.assertEqual(
                report["verification"], "unverified_numeric_comparison_not_tf_parity"
            )

            report_file = out_dir / "conversion_fidelity_report.json"
            self.assertTrue(report_file.exists())
            saved = json.loads(report_file.read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "UNVERIFIED")
            self.assertEqual(saved["numeric_status"], "PASS")


if __name__ == "__main__":
    unittest.main()
