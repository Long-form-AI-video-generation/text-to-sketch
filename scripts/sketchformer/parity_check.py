"""Compare archived exports or verify parity by freshly running both models."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from evals.conversion_fidelity import compute_parity_metrics, validate_thresholds
from models.sketchformer.pretrained import fingerprint_tensorflow_checkpoint
from scripts.sketchformer.config import compose_training_config
from scripts.sketchformer.parity_inputs import (
    LAYOUT,
    LAYOUT_JSON,
    WIDTH,
    export_identity,
    file_sha256,
    validate_input,
    write_logits,
)
from scripts.sketchformer.tf_reference_export import (
    add_dataset_arguments,
    add_reference_arguments,
    export_reference,
)
from scripts.sketchformer.tf_runtime import runtime_command


def _candidate_model(config: str, experiment: str) -> tuple[dict, str]:
    model = compose_training_config(config, experiment=experiment)["model"]
    architecture = model["architecture"]
    if (
        model["input"]["type"] != "tok_dict"
        or int(model["input"]["max_seq_len"]) < WIDTH
        or architecture.get("latent_expander_base_length") != WIDTH
        or architecture.get("tf_short_sequence_compatibility") is not True
    ):
        raise ValueError(
            "Candidate requires a 200-position tok-dict memory base and "
            "architecture.tf_short_sequence_compatibility: true"
        )
    layout = model["input"]["token_dictionary"]
    if any(layout.get(key) != value for key, value in LAYOUT.items()):
        raise ValueError("Candidate token dictionary layout differs from original")
    return model, hashlib.sha256(json.dumps(model, sort_keys=True).encode()).hexdigest()


def _checkpoint_identity(checkpoint: Path, inputs: dict, source_sha: str) -> str:
    from safetensors import safe_open

    with safe_open(str(checkpoint), framework="pt", device="cpu") as source:
        metadata = source.metadata() or {}
    expected = {
        "codebook_sha256": inputs["metadata"]["codebook_sha256"],
        "original_token_dict_sha256": inputs["metadata"]["original_dictionary_sha256"],
        "source_tf_checkpoint_sha256": source_sha,
        "token_layout_json": LAYOUT_JSON,
    }
    wrong = [key for key, value in expected.items() if metadata.get(key) != value]
    if wrong:
        raise ValueError(f"Converted checkpoint lacks matching origin identity: {', '.join(wrong)}")
    return file_sha256(checkpoint)


def export_converted(
    input_path: Path,
    checkpoint: Path,
    original_checkpoint: Path,
    original_dictionary: Path,
    codebook: Path,
    output_path: Path,
    *,
    data_root: Path,
    config: str = "configs/train.yaml",
    experiment: str = "anime_tok_dict_long",
) -> None:
    import torch
    from safetensors.torch import load_file

    from builders import build_model
    from dataloaders.masks import build_sequence_masks

    input_sha = file_sha256(input_path)
    inputs = validate_input(
        input_path, data_root=data_root, original_dictionary=original_dictionary, codebook=codebook,
    )
    source_sha = fingerprint_tensorflow_checkpoint(original_checkpoint)
    checkpoint_sha = _checkpoint_identity(checkpoint, inputs, source_sha)
    model_config, model_config_sha = _candidate_model(config, experiment)
    state = load_file(checkpoint, device="cpu")
    invalid = [key for key, value in state.items()
               if value.is_floating_point() and not torch.isfinite(value).all()]
    if invalid:
        raise ValueError(f"Converted checkpoint has non-finite weights: {', '.join(invalid)}")
    model = build_model(model_config)
    model.load_state_dict(state, strict=True)
    model.eval()
    tokens = torch.from_numpy(inputs["tokens"])
    batch = {
        "tokens": tokens,
        "targets": tokens,
        **build_sequence_masks(
            inputs["lengths"].tolist(), max_length=WIDTH, device=tokens.device,
        ),
    }
    with torch.no_grad():
        prediction = model(batch).reconstruction.token_logits
    logits = prediction.cpu().float().numpy()
    write_logits(output_path, logits, inputs, {
        **export_identity(input_sha, inputs, source_sha),
        "framework": "pytorch_converted",
        "converted_checkpoint_sha256": checkpoint_sha,
        "candidate_model_config_sha256": model_config_sha,
    })


def _read_logits(path: Path, inputs: dict, expected: dict) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        required = {"logits", "tokens", "lengths", "sample_ids", "metadata"}
        if not required.issubset(archive.files):
            raise ValueError(f"Missing export fields in {path}: {sorted(required - set(archive.files))}")
        metadata = json.loads(str(archive["metadata"].item()))
        if not isinstance(metadata, dict) or any(metadata.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Export identity mismatch for {path}")
        for key in ("tokens", "lengths", "sample_ids"):
            actual = archive[key]
            if actual.dtype != inputs[key].dtype or not np.array_equal(actual, inputs[key]):
                raise ValueError(f"Export {path} changed input {key}")
        logits = archive["logits"]
    shape = (len(inputs["lengths"]), WIDTH - 1, LAYOUT["vocab_size"])
    if logits.shape != shape or logits.dtype != np.float32:
        raise ValueError(f"Export {path} requires float32 logits {shape}")
    return logits


def compare_exports(
    candidate_path: Path,
    reference_path: Path,
    input_path: Path,
    *,
    candidate_checkpoint: Path,
    original_checkpoint: Path,
    original_config: Path,
    original_dictionary: Path,
    codebook: Path,
    data_root: Path,
    config: str = "configs/train.yaml",
    experiment: str = "anime_tok_dict_long",
    min_cosine: float = 0.999,
    min_agreement: float = 0.99,
    max_abs_diff: float = 0.01,
) -> dict:
    """Check archive identities and metrics, without trusting claimed framework provenance."""
    validate_thresholds(min_cosine, min_agreement, max_abs_diff)
    input_sha = file_sha256(input_path)
    inputs = validate_input(
        input_path, data_root=data_root, original_dictionary=original_dictionary, codebook=codebook,
    )
    source_sha = fingerprint_tensorflow_checkpoint(original_checkpoint)
    checkpoint_sha = _checkpoint_identity(candidate_checkpoint, inputs, source_sha)
    _, model_config_sha = _candidate_model(config, experiment)
    identity = export_identity(input_sha, inputs, source_sha)
    original_config_sha = file_sha256(original_config)
    reference = _read_logits(reference_path, inputs, {
        **identity, "framework": "tensorflow_original",
        "original_config_sha256": original_config_sha,
    })
    candidate = _read_logits(candidate_path, inputs, {
        **identity, "framework": "pytorch_converted",
        "converted_checkpoint_sha256": checkpoint_sha,
        "candidate_model_config_sha256": model_config_sha,
    })
    result = compute_parity_metrics(
        candidate, reference, min_cosine=min_cosine, min_agreement=min_agreement,
        max_abs_diff=max_abs_diff, require_all_predictions_match=True,
        lengths=inputs["lengths"] - 1,
    )
    return {
        **result, **identity,
        "numeric_status": result["status"],
        "status": "UNVERIFIED",
        "verification": "unverified_archived_logits",
        "dataset_build_id": inputs["metadata"]["dataset_build_id"],
        "dataset_split": inputs["metadata"]["dataset_split"],
        "dataset_metadata_sha256": inputs["metadata"]["dataset_metadata_sha256"],
        "source_rows": inputs["metadata"]["source_rows"],
        "sample_ids": inputs["sample_ids"].tolist(),
        "reference_sha256": file_sha256(reference_path),
        "candidate_sha256": file_sha256(candidate_path),
        "original_config_sha256": original_config_sha,
        "converted_checkpoint_sha256": checkpoint_sha,
        "candidate_model_config_sha256": model_config_sha,
    }


def _compare_command(args: argparse.Namespace, candidate: Path, reference: Path) -> dict:
    return compare_exports(
        candidate, reference, args.input, candidate_checkpoint=args.checkpoint,
        original_checkpoint=args.original_checkpoint, original_config=args.original_config,
        original_dictionary=args.original_dictionary, codebook=args.codebook, data_root=args.data_root,
        config=args.config, experiment=args.experiment, min_cosine=args.min_cosine,
        min_agreement=args.min_agreement, max_abs_diff=args.max_abs_diff,
    )


def _export_candidate(args: argparse.Namespace, output: Path) -> None:
    export_converted(
        args.input, args.checkpoint, args.original_checkpoint,
        args.original_dictionary, args.codebook, output,
        data_root=args.data_root, config=args.config, experiment=args.experiment,
    )


def _verify_command(args: argparse.Namespace) -> dict:
    validate_thresholds(args.min_cosine, args.min_agreement, args.max_abs_diff)
    with TemporaryDirectory(prefix="sketchformer-parity-") as directory:
        candidate, reference = Path(directory) / "candidate.npz", Path(directory) / "reference.npz"
        _export_candidate(args, candidate)
        export_reference(
            args.input, args.original_checkpoint, args.original_config,
            args.original_dictionary, args.codebook, reference,
            data_root=args.data_root, original_root=args.original_root, runtime=runtime_command(args),
        )
        report = _compare_command(args, candidate, reference)
    report["status"] = report["numeric_status"]
    report["verification"] = "fresh_original_tensorflow_vs_converted_pytorch"
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("export-torch", "Run the converted PyTorch checkpoint"),
        ("compare", "Validate and score archived logits without verifying their producer"),
        ("verify", "Run both models on fresh shared inputs and gate measured parity"),
    ):
        command = commands.add_parser(name, help=help_text)
        add_dataset_arguments(command)
        command.add_argument("--input", type=Path, required=True)
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--original-checkpoint", type=Path, required=True)
        command.add_argument("--config", default="configs/train.yaml")
        command.add_argument("--experiment", default="anime_tok_dict_long")
    commands.choices["export-torch"].add_argument("--output", type=Path, required=True)
    compare = commands.choices["compare"]
    compare.add_argument("--reference", type=Path, required=True)
    compare.add_argument("--candidate", type=Path, required=True)
    verify = commands.choices["verify"]
    add_reference_arguments(verify)
    for command in (compare, verify):
        command.add_argument("--original-config", type=Path, required=True)
        command.add_argument("--output-dir", type=Path)
        command.add_argument("--min-cosine", type=float, default=0.999)
        command.add_argument("--min-agreement", type=float, default=0.99)
        command.add_argument("--max-abs-diff", type=float, default=0.01)
    args = parser.parse_args()
    if args.command == "export-torch":
        _export_candidate(args, args.output)
        return 0
    if args.command == "verify":
        report = _verify_command(args)
    else:
        report = _compare_command(args, args.candidate, args.reference)
    rendered = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "conversion_fidelity_report.json").write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["numeric_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
