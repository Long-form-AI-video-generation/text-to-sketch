"""Regression fixtures for published parity inputs and unverified archive scoring."""

import hashlib
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import save_file

from models.sketchformer.pretrained import fingerprint_tensorflow_checkpoint
from prep_data.prepare_sketchformer_tokens import _stage_publication, save_chunk
from scripts.sketchformer.config import compose_training_config
from scripts.sketchformer.parity_check import compare_exports, export_converted
from scripts.sketchformer.parity_inputs import (
    LAYOUT,
    LAYOUT_JSON,
    LOGIT_LAYOUT,
    WIDTH,
    file_sha256,
    select_real_sequences,
    validate_input,
)


class ParityArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dictionary = self.root / "original.pkl"
        self.codebook = self.root / "codebook.npy"
        centers = np.arange(2000, dtype=np.float32).reshape(1000, 2)
        self.dictionary.write_bytes(pickle.dumps(SimpleNamespace(cluster_centers_=centers)))
        np.save(self.codebook, centers)
        self.input = self.root / "input.npz"
        self.reference = self.root / "tf.npz"
        self.candidate = self.root / "torch.npz"
        self.checkpoint = self.root / "weights.safetensors"
        self.prefix = self.root / "ckpt-12"
        self.original_config = self.root / "original-config.json"
        self.original_config.write_text(
            '{"max_seq_len":200,"token_type":"dictionary","use_continuous_data":false,"do_reconstruction":true}',
            encoding="utf-8",
        )
        self.prefix.with_suffix(".index").write_bytes(b"fixture index")
        self.prefix.with_suffix(".data-00000-of-00001").write_bytes(b"fixture data")
        self.tf_hash = fingerprint_tensorflow_checkpoint(self.prefix)
        self.dictionary_sha = file_sha256(self.dictionary)
        self.codebook_sha = file_sha256(self.codebook)
        self.model = compose_training_config("configs/train.yaml", experiment="anime_tok_dict_long")["model"]
        self.model_sha = hashlib.sha256(json.dumps(self.model, sort_keys=True).encode()).hexdigest()
        self.save_checkpoint()
        self.dataset = self.root / "prepared"
        self.dataset.mkdir()
        self.build_id = "pinned"
        self.relative_chunk = f"versions/{self.build_id}/valid.npz"
        self.publish(self.build_id, self.codebook_sha)
        select_real_sequences(self.dataset, "valid", 2, self.dictionary, self.codebook, self.input)
        with np.load(self.input, allow_pickle=False) as archive:
            self.tokens = archive["tokens"]
            self.lengths = archive["lengths"]
            self.ids = archive["sample_ids"]
            self.input_meta = json.loads(str(archive["metadata"].item()))
        self.logits = np.zeros((2, WIDTH - 1, LAYOUT["vocab_size"]), dtype=np.float32)
        self.logits[:, :, 1] = 2.0
        self.save_exports()

    def publish(self, build_id, dictionary_fingerprint):
        registry = {
            **LAYOUT, "format": "tok_dict", "schema_version": 3,
            "is_published": True, "build_id": build_id,
            "report_file": f"versions/{build_id}/preparation_report.json",
            "dictionary_fingerprint": dictionary_fingerprint,
        }
        raw = np.zeros((3, WIDTH + 1), dtype=np.uint16)
        raw[0, :] = 9
        raw[1, 0] = 1
        raw[2, :2] = [2, 3]
        with _stage_publication(self.dataset, build_id) as staging:
            (staging / "preparation_report.json").write_text("{}", encoding="utf-8")
            for split, name in (("train", "train_000.npz"), ("valid", "valid.npz"), ("test", "test.npz")):
                ids = [f"{split}-long", f"{split}-short1", f"{split}-short2"]
                save_chunk(staging / name, list(raw), [0] * len(raw), ids)
                registry.update({
                    f"{split}_chunks": np.asarray([f"versions/{build_id}/{name}"]),
                    f"{split}_chunk_counts": np.asarray([len(raw)], dtype=np.int32),
                    f"{split}_sample_ids": np.asarray(ids),
                    f"n_samples_{split}": len(raw),
                })
            np.savez(staging / "meta.npz", **registry)

    def save_checkpoint(self, **overrides):
        save_file({"incomplete.fixture": torch.zeros(1)}, str(self.checkpoint), metadata={
            "codebook_sha256": self.codebook_sha,
            "original_token_dict_sha256": self.dictionary_sha,
            "source_tf_checkpoint_sha256": self.tf_hash,
            "token_layout_json": LAYOUT_JSON,
            **overrides,
        })

    def save_input(self):
        np.savez(self.input, tokens=self.tokens, lengths=self.lengths,
                 sample_ids=self.ids, metadata=json.dumps(self.input_meta))

    def save_exports(self, reference=None, candidate=None, reference_meta=None,
                     candidate_meta=None, candidate_ids=None):
        common = {"input_sha256": file_sha256(self.input),
                  "source_tf_checkpoint_sha256": self.tf_hash,
                  "codebook_sha256": self.codebook_sha,
                  "original_dictionary_sha256": self.dictionary_sha,
                  "token_layout_json": LAYOUT_JSON,
                  "logit_layout": LOGIT_LAYOUT}
        ref = {**common, "framework": "tensorflow_original",
               "original_config_sha256": file_sha256(self.original_config)}
        cand = {**common, "framework": "pytorch_converted",
                "converted_checkpoint_sha256": file_sha256(self.checkpoint),
                "candidate_model_config_sha256": self.model_sha}
        np.savez(self.reference, logits=self.logits if reference is None else reference,
                 tokens=self.tokens, lengths=self.lengths, sample_ids=self.ids,
                 metadata=json.dumps(ref if reference_meta is None else {**ref, **reference_meta}))
        np.savez(self.candidate, logits=self.logits if candidate is None else candidate,
                 tokens=self.tokens, lengths=self.lengths,
                 sample_ids=self.ids if candidate_ids is None else candidate_ids,
                 metadata=json.dumps(cand if candidate_meta is None else {**cand, **candidate_meta}))

    def compare(self, **options):
        return compare_exports(
            self.candidate, self.reference, self.input, candidate_checkpoint=self.checkpoint,
            original_checkpoint=self.prefix, original_config=self.original_config,
            original_dictionary=self.dictionary, codebook=self.codebook, data_root=self.dataset,
            **options,
        )

    def validate(self):
        return validate_input(self.input, data_root=self.dataset,
                              original_dictionary=self.dictionary, codebook=self.codebook)

    def test_selects_padded_short_rows_of_exact_published_chunk(self):
        self.assertEqual(self.ids.tolist(), ["valid-short1", "valid-short2"])
        self.assertEqual(self.lengths.tolist(), [3, 4])
        self.assertEqual(self.tokens[0, :4].tolist(), [1002, 1, 1003, 0])
        self.assertEqual(self.tokens[1, :5].tolist(), [1002, 2, 3, 1003, 0])
        self.assertEqual(self.input_meta["source_rows"], [
            {"file": self.relative_chunk, "index": 1},
            {"file": self.relative_chunk, "index": 2},
        ])

    def test_remains_pinned_after_new_active_publication(self):
        self.publish("new-active", "different codebook fingerprint")
        self.assertEqual(self.compare()["dataset_build_id"], self.build_id)
        with self.assertRaisesRegex(ValueError, "dictionary_fingerprint"):
            select_real_sequences(self.dataset, "valid", 2, self.dictionary,
                                  self.codebook, self.root / "second.npz")
        self.input_meta["dataset_build_id"] = "new-active"
        self.save_input()
        with self.assertRaisesRegex(ValueError, "dictionary_fingerprint"):
            self.compare()

    def test_matching_archives_only_pass_numeric_checks_and_ignore_padding(self):
        modified = self.logits.copy()
        modified[0, 2:, :] = np.nan
        modified[1, 3:, :] = np.inf
        self.save_exports(candidate=modified)
        result = self.compare()
        self.assertEqual(result["status"], "UNVERIFIED")
        self.assertEqual(result["numeric_status"], "PASS")
        self.assertEqual(result["num_positions_evaluated"], 5)
        self.assertEqual(result["verification"], "unverified_archived_logits")

    def test_altered_logit_without_argmax_change_fails(self):
        modified = self.logits.copy()
        modified[0, 0, 1] += 0.1
        self.save_exports(candidate=modified)
        result = self.compare()
        self.assertEqual(result["numeric_status"], "FAIL")
        self.assertFalse(result["thresholds"]["absolute_difference_passed"])

    def test_altered_nonpadding_logits_fail(self):
        modified = self.logits.copy()
        modified[0, 0, 1] = -2
        modified[0, 0, 2] = 3
        self.save_exports(candidate=modified)
        self.assertEqual(self.compare()["numeric_status"], "FAIL")

    def test_non_tf_reference_and_mismatched_samples_rejected(self):
        self.save_exports(reference_meta={"framework": "pytorch_converted"})
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            self.compare()
        self.save_exports(reference_meta={"original_config_sha256": "wrong"})
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            self.compare()
        self.save_exports(candidate_ids=self.ids[::-1])
        with self.assertRaisesRegex(ValueError, "sample_ids"):
            self.compare()

    def test_wrong_codebook_checkpoint_and_changed_input_rejected(self):
        self.input_meta["codebook_sha256"] = "wrong"
        self.save_input()
        with self.assertRaisesRegex(ValueError, "dictionary/codebook"):
            self.compare()
        self.input_meta["codebook_sha256"] = self.codebook_sha
        self.save_input()
        self.save_checkpoint(source_tf_checkpoint_sha256="wrong")
        with self.assertRaisesRegex(ValueError, "checkpoint lacks"):
            self.compare()
        self.save_checkpoint(original_token_dict_sha256="changed pickle")
        with self.assertRaisesRegex(ValueError, "original_token_dict_sha256"):
            self.compare()
        self.save_checkpoint()
        self.tokens[0, 1] = 4
        self.save_input()
        with self.assertRaisesRegex(ValueError, "differs from real prepared sample"):
            self.compare()

    def test_dataset_source_is_required_and_tampering_is_detected(self):
        rows = self.input_meta.pop("source_rows")
        self.save_input()
        with self.assertRaisesRegex(ValueError, "source rows"):
            self.compare()
        self.input_meta["source_rows"] = [
            {"file": "versions/pinned/test.npz", "index": 1}, rows[1],
        ]
        self.save_input()
        with self.assertRaisesRegex(ValueError, "registered source file"):
            self.compare()
        self.input_meta["source_rows"] = rows
        self.save_input()
        (self.dataset / self.relative_chunk).write_bytes(b"modified dataset")
        with self.assertRaisesRegex(ValueError, "source changed"):
            self.compare()

    def test_invalid_tokens_and_padding_rejected(self):
        self.tokens[0, 3] = 1
        self.save_input()
        with self.assertRaisesRegex(ValueError, "padding"):
            self.validate()
        self.tokens[0, 3] = 0
        self.tokens[1, 1] = LAYOUT["eos_token_id"]
        self.save_input()
        with self.assertRaisesRegex(ValueError, "Interior EOS"):
            self.validate()
        self.tokens[1, 1] = 2
        self.ids[1] = self.ids[0]
        self.save_input()
        with self.assertRaisesRegex(ValueError, "unique"):
            self.validate()

    def test_candidate_configuration_must_enable_tf_compatibility(self):
        config = self.root / "model.yaml"
        self.model["architecture"]["tf_short_sequence_compatibility"] = False
        config.write_text(json.dumps({"model": self.model}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "tf_short_sequence_compatibility"):
            self.compare(config=str(config))

    def test_missing_weight_prevents_a_candidate_export(self):
        output = self.root / "missing.npz"
        with self.assertRaisesRegex(RuntimeError, "Missing key"):
            export_converted(self.input, self.checkpoint, self.prefix, self.dictionary,
                             self.codebook, output, data_root=self.dataset)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
