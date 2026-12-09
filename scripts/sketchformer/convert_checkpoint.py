"""Convert released TensorFlow Sketchformer checkpoints to native weights."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def _add_project_to_path() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").exists() and (parent / "configs").exists():
            sys.path.insert(0, str(parent))
            return parent
    raise RuntimeError("Could not find project root directory.")


PROJECT_ROOT = _add_project_to_path()

from builders import build_model
from models.sketchformer.checkpoint_mapping import convert_tok_dict_tensorflow_state
from models.sketchformer.pretrained import (
    fingerprint_tensorflow_checkpoint,
    inspect_tensorflow_checkpoint,
)
from scripts.sketchformer.parity_inputs import released_codebook
from scripts.sketchformer.config import compose_training_config
from scripts.sketchformer.tf_runtime import add_runtime_arguments, run_worker, runtime_command


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--codebook-path",
        default="data/processed/sketch_token/codebook.npy",
        help="Ordered codebook.npy matching the released TensorFlow tokenizer.",
    )
    parser.add_argument(
        "--original-token-dict",
        default="sketchformer/prep_data/sketch_token/token_dict.pkl",
        help="Released TensorFlow tokenizer pickle, checked against --codebook-path.",
    )
    parser.add_argument("--source-format", choices=["tensorflow", "torch"], default="tensorflow")
    add_runtime_arguments(parser)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _load_tensorflow_checkpoint(prefix: Path, runtime: list[str]) -> dict[str, np.ndarray]:
    with TemporaryDirectory(prefix="sketchformer-checkpoint-") as directory:
        output = Path(directory) / "tensors.npz"
        run_worker(runtime, "checkpoint-tensors", checkpoint=prefix, output=output)
        with np.load(output, allow_pickle=False) as tensors:
            return {key: tensors[key] for key in tensors.files}


def _conversion_identity(
    source: Path,
    codebook_path: Path,
    original_token_dict: Path,
    model_config: dict,
) -> dict[str, str]:
    count, original_sha, codebook_sha = released_codebook(original_token_dict, codebook_path)
    token_config = model_config["input"]["token_dictionary"]
    keys = (
        "codebook_size",
        "motion_token_offset",
        "pad_token_id",
        "sep_token_id",
        "sos_token_id",
        "eos_token_id",
        "vocab_size",
    )
    layout = {key: int(token_config[key]) for key in keys}
    expected = {
        "codebook_size": count,
        "motion_token_offset": 1,
        "pad_token_id": 0,
        "sep_token_id": count + 1,
        "sos_token_id": count + 2,
        "eos_token_id": count + 3,
        "vocab_size": count + 4,
    }
    if layout != expected:
        raise ValueError(
            f"Native token layout {layout} differs from released {expected}"
        )
    return {
        "codebook_sha256": codebook_sha,
        "token_layout_json": json.dumps(layout, sort_keys=True, separators=(",", ":")),
        "source_tf_checkpoint_sha256": fingerprint_tensorflow_checkpoint(source),
        "original_token_dict_sha256": original_sha,
    }


def main() -> int:
    args = parse_args()
    config = compose_training_config(args.config, experiment=args.experiment)
    source = PROJECT_ROOT / args.source
    output = PROJECT_ROOT / args.output
    checkpoint = inspect_tensorflow_checkpoint(source)

    print(f"model={config['model']['name']}")
    print(f"source={source}")
    print(f"output={output}")
    print(f"source_format={args.source_format}")
    if args.source_format == "tensorflow":
        print(f"tensorflow_index={checkpoint.index_file}")
        print(f"tensorflow_data_shards={len(checkpoint.data_files)}")
        print(f"tensorflow_checkpoint_complete={checkpoint.exists}")

    if args.dry_run:
        return 0

    if args.source_format == "tensorflow":
        if not checkpoint.exists:
            raise SystemExit(f"Incomplete TensorFlow checkpoint source: {checkpoint.prefix}")
        identity = _conversion_identity(
            checkpoint.prefix,
            PROJECT_ROOT / args.codebook_path,
            PROJECT_ROOT / args.original_token_dict,
            config["model"],
        )
        model = build_model(config["model"])
        tf_state = _load_tensorflow_checkpoint(checkpoint.prefix, runtime_command(args))
        converted, report = convert_tok_dict_tensorflow_state(
            tf_state,
            model.state_dict(),
            target_seq_len=int(config["model"]["input"]["max_seq_len"]),
        )
        if report.missing_target_keys:
            raise ValueError(f"TensorFlow checkpoint is missing required weights: {', '.join(report.missing_target_keys)}")
        import torch

        nonfinite = [key for key, value in converted.items()
                     if value.is_floating_point() and not torch.isfinite(value).all()]
        if nonfinite:
            raise ValueError(f"TensorFlow checkpoint contains non-finite weights: {', '.join(nonfinite)}")
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.suffix == ".safetensors":
            from safetensors.torch import save_file

            save_file(converted, str(output), metadata=identity)
        else:
            torch.save(
                {
                    "state_dict": converted,
                    "conversion_report": report.__dict__,
                    "provenance": identity,
                },
                output,
            )
        print(f"converted_keys={len(report.converted_keys)}")
        print(f"skipped_keys={len(report.skipped_keys)}")
        print(f"missing_target_keys={len(report.missing_target_keys)}")
        print(f"initialized_long_sequence_keys={len(report.initialized_keys)}")
        print(f"codebook_sha256={identity['codebook_sha256']}")
        print(f"source_tf_checkpoint_sha256={identity['source_tf_checkpoint_sha256']}")
        return 0

    raise SystemExit(
        "Torch-to-native conversion is not needed yet; use scripts/sketchformer/export.py "
        "for PyTorch checkpoints."
    )


if __name__ == "__main__":
    raise SystemExit(main())
