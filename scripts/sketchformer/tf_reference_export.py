"""Select real short inputs and export logits via the released TensorFlow runtime."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from models.sketchformer.pretrained import fingerprint_tensorflow_checkpoint
from scripts.sketchformer.parity_inputs import (
    DEFAULT_CODEBOOK,
    SPLITS,
    export_identity,
    file_sha256,
    select_real_sequences,
    validate_input,
    write_logits,
)
from scripts.sketchformer.tf_runtime import add_runtime_arguments, run_worker, runtime_command


def export_reference(
    input_path: Path,
    checkpoint: Path,
    original_config: Path,
    original_dictionary: Path,
    codebook: Path,
    output: Path,
    *,
    data_root: Path,
    original_root: Path,
    runtime: list[str],
) -> None:
    input_sha = file_sha256(input_path)
    inputs = validate_input(
        input_path, data_root=data_root, original_dictionary=original_dictionary, codebook=codebook,
    )
    checkpoint_sha = fingerprint_tensorflow_checkpoint(checkpoint)
    config_sha = file_sha256(original_config)
    with TemporaryDirectory(prefix="sketchformer-tf-") as directory:
        root = Path(directory)
        worker_input, worker_output = root / "inputs.npz", root / "logits.npy"
        np.savez(worker_input, tokens=inputs["tokens"])
        run_worker(runtime, "logits", original_root=original_root, original_config=original_config,
                   checkpoint=checkpoint, input=worker_input, output=worker_output)
        logits = np.load(worker_output, allow_pickle=False)
    write_logits(output, logits, inputs, {
        **export_identity(input_sha, inputs, checkpoint_sha),
        "framework": "tensorflow_original",
        "original_config_sha256": config_sha,
    })


def add_dataset_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-root", type=Path, required=True,
                        help="Published dataset root containing meta.npz and versions/")
    parser.add_argument("--original-dictionary", type=Path, required=True)
    parser.add_argument("--codebook", type=Path, default=DEFAULT_CODEBOOK)


def add_reference_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--original-root", type=Path, default=Path("sketchformer"),
                        help="Path to the released TensorFlow Sketchformer checkout")
    add_runtime_arguments(parser)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    select = commands.add_parser("select", help="Select untruncated short sequences from prepared data")
    select.add_argument("--split", choices=SPLITS, default="valid")
    select.add_argument("--samples", type=int, default=8)
    export = commands.add_parser("export-tf", help="Run original TF checkpoint on saved real tokens")
    for command in (select, export):
        add_dataset_arguments(command)
        command.add_argument("--input", type=Path, required=True)
    add_reference_arguments(export)
    export.add_argument("--checkpoint", type=Path, required=True)
    export.add_argument("--original-config", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "select":
        select_real_sequences(args.data_root, args.split, args.samples,
                              args.original_dictionary, args.codebook, args.input)
    else:
        export_reference(args.input, args.checkpoint, args.original_config,
                         args.original_dictionary, args.codebook, args.output,
                         data_root=args.data_root, original_root=args.original_root,
                         runtime=runtime_command(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
