from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from dataloaders import StrokeSequenceDataset
from tests.dataset_fixture import write_token_build


def _stroke(length: int) -> np.ndarray:
    rows = []
    for index in range(length):
        pen_state = 1.0 if index == length - 1 else 0.0
        rows.append([0.1 * index, 0.05 * index, pen_state])
    return np.asarray(rows, dtype=np.float32)


def _write_chunk(path: Path, lengths: list[int]) -> None:
    sketches = np.asarray([_stroke(length) for length in lengths], dtype=object)
    labels = np.zeros(len(lengths), dtype=np.int32)
    np.savez_compressed(path, x=sketches, y=labels)


class StrokeSequenceDatasetTest(unittest.TestCase):
    def test_loads_sketchformer_ready_train_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_chunk(root / "train_000.npz", [3, 5])
            _write_chunk(root / "valid.npz", [4])
            _write_chunk(root / "test.npz", [2])
            np.savez(root / "meta.npz", n_classes=1)

            dataset = StrokeSequenceDataset(root, split="train")

            self.assertEqual(len(dataset), 2)
            sample = dataset[0]
            self.assertEqual(sample["stroke3"].shape, (3, 3))
            self.assertEqual(sample["label"], 0)
            self.assertEqual(sample["length"], 3)
            self.assertEqual(dataset.metadata["n_classes"], 1)

    def test_loads_tok_dict_train_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_token_build(
                root, "sample-build",
                train=[("first", [1002, 1, 1003]), ("second", [1002, 2, 1001, 1003])],
            )

            dataset = StrokeSequenceDataset(
                root,
                split="train",
                format_type="tok_dict",
            )

            self.assertEqual(len(dataset), 2)
            sample = dataset[0]
            self.assertEqual(sample["tokens"].tolist(), [1002, 1, 1003])
            self.assertNotIn("stroke3", sample)
            self.assertEqual(sample["length"], 3)

    def test_versioned_metadata_rejects_same_count_swapped_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            version = write_token_build(
                root, "sample-build",
                train=[("first", [1002, 1, 1003]), ("second", [1002, 2, 1003])],
            )
            np.savez(
                version / "train_000.npz",
                x=[[1002, 2, 1003], [1002, 1, 1003]], y=[0, 0],
                sample_ids=["second", "first"],
            )
            with self.assertRaisesRegex(ValueError, "Sample IDs mismatch"):
                StrokeSequenceDataset(root, split="train", format_type="tok_dict")

    def test_versioned_metadata_rejects_missing_chunk_or_metadata_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            version = write_token_build(root, "sample-build", train=[("first", [1002, 1, 1003])])
            np.savez(version / "train_000.npz", x=[[1002, 1, 1003]], y=[0])
            with self.assertRaisesRegex(ValueError, "Missing sample_ids in published chunk"):
                StrokeSequenceDataset(root, split="train", format_type="tok_dict")
            with np.load(root / "meta.npz") as metadata:
                keys = {key: metadata[key] for key in metadata.files if key != "train_sample_ids"}
            np.savez(root / "meta.npz", **keys)
            with self.assertRaisesRegex(ValueError, "Missing train_sample_ids in published metadata"):
                StrokeSequenceDataset(root, split="train", format_type="tok_dict")

    def test_unversioned_token_metadata_requires_fresh_rebuild(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(root / "meta.npz", format="tok_dict", is_published=True)
            with self.assertRaisesRegex(ValueError, "rebuild the dataset at a fresh path"):
                StrokeSequenceDataset(root, split="train", format_type="tok_dict")

    def test_raises_for_missing_split_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                StrokeSequenceDataset(Path(tmp), split="train")


if __name__ == "__main__":
    unittest.main()
