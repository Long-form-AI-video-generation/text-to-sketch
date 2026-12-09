"""Report curriculum stage statistics before training.

Prints, for each planned curriculum stage:
  - Number of training and validation drawings that fit the stage limit.
  - Length distribution (min, p25, median, p75, max).
  - Planned optimizer updates and the effective warmup budget.
  - Minimum drawings actually used per epoch after batch limits.

Exits with code 1 if any stage would train on fewer than --min-examples drawings.

Usage
-----
    python -m scripts.sketchformer.stage_report --config configs/train.yaml \
        --experiment anime_tok_dict_long

    # or via entry-point once installed:
    tts-stage-report --experiment anime_tok_dict_long
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any


def _add_project_to_path() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").exists() and (parent / "configs").exists():
            sys.path.insert(0, str(parent))
            return parent
    raise RuntimeError("Could not find project root directory.")


PROJECT_ROOT = _add_project_to_path()

import numpy as np

from builders.config_utils import get_nested
from dataloaders import StrokeSequenceDataModule
from scripts.sketchformer.config import compose_training_config, parse_batch_limit
from scripts.sketchformer.curriculum import StagePlan, clamp_warmup, parse_curriculum, plan_stage


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--limit-train-batches", type=parse_batch_limit, default=None)
    parser.add_argument(
        "--min-examples",
        type=int,
        default=10,
        help="Fail if any stage trains on fewer drawings per epoch than this.",
    )
    return parser.parse_args()


def _length_stats(lengths: list[int]) -> dict[str, int]:
    """Return min/p25/median/p75/max for a list of lengths."""
    if not lengths:
        return {"min": 0, "p25": 0, "median": 0, "p75": 0, "max": 0}
    arr = np.array(lengths)
    return {
        "min": int(arr.min()),
        "p25": int(np.percentile(arr, 25)),
        "median": int(np.median(arr)),
        "p75": int(np.percentile(arr, 75)),
        "max": int(arr.max()),
    }


def _report_stages(
    config: dict[str, Any],
    *,
    min_examples: int = 10,
) -> bool:
    """Print stage statistics.  Returns True if all stages are viable."""

    max_length = int(get_nested(config, "data.sequence.max_length"))
    stages = parse_curriculum(config["trainer"], default_max_length=max_length)

    datamodule = StrokeSequenceDataModule(
        config["data"],
        project_root=PROJECT_ROOT,
        seed=int(get_nested(config, "project.seed", 42)),
    )
    datamodule.setup("fit")
    assert datamodule.train_dataset is not None
    assert datamodule.valid_dataset is not None

    train_lengths = datamodule.train_dataset.lengths
    valid_lengths = datamodule.valid_dataset.lengths

    batch_size = int(get_nested(config, "data.batching.batch_size", 2))
    accumulate = int(
        get_nested(config, "trainer.training.accumulate_grad_batches", 1)
    )
    target_tokens = int(
        get_nested(config, "trainer.training.target_tokens_per_step", 0) or 0
    )
    warmup_steps = int(get_nested(config, "optimizer.scheduler.warmup_steps", 0))
    limit_train = get_nested(config, "trainer.training.limit_train_batches", 1.0)

    all_viable = True

    # Header.
    print(f"Dataset: train={len(train_lengths)} valid={len(valid_lengths)}")
    print(
        f"Overall length: train min={min(train_lengths)} "
        f"median={int(np.median(train_lengths))} "
        f"max={max(train_lengths)}"
    )
    print(
        f"Overall length: valid min={min(valid_lengths)} "
        f"median={int(np.median(valid_lengths))} "
        f"max={max(valid_lengths)}"
    )
    print(f"Batch size={batch_size}  accumulate={accumulate}  "
          f"target_tokens={target_tokens}  warmup_steps={warmup_steps}")
    print()

    for index, stage in enumerate(stages):
        train_fitting = [l for l in train_lengths if l <= stage.max_length]
        valid_fitting = [l for l in valid_lengths if l <= stage.max_length]

        plan = (
            plan_stage(
                datamodule.train_dataloader(stage.max_length),
                epochs=stage.epochs,
                accumulate=accumulate,
                target_tokens=target_tokens,
                limit_train=limit_train,
                count_drawings=True,
            )
            if train_fitting
            else StagePlan(0, 0, 0)
        )
        used = plan.min_drawings_per_epoch
        assert used is not None
        effective_warmup = clamp_warmup(warmup_steps, plan.optimizer_updates)

        train_stats = _length_stats(train_fitting)
        valid_stats = _length_stats(valid_fitting)

        status_flags: list[str] = []
        if not plan.optimizer_updates:
            status_flags.append("NO_UPDATES")
            all_viable = False
        elif used < min_examples:
            status_flags.append(f"TINY(<{min_examples})")
            all_viable = False

        flag_str = f"  *** {', '.join(status_flags)} ***" if status_flags else ""

        print(f"Stage {index + 1}/{len(stages)}: {stage.name}{flag_str}")
        print(f"  max_length={stage.max_length}  epochs={stage.epochs}  "
              f"lr={stage.learning_rate:.8g}  trainable={stage.trainable}")
        print(f"  train: {len(train_fitting)} examples  "
              f"(min={train_stats['min']}  p25={train_stats['p25']}  "
              f"median={train_stats['median']}  p75={train_stats['p75']}  "
              f"max={train_stats['max']})")
        print(f"  valid: {len(valid_fitting)} examples  "
              f"(min={valid_stats['min']}  p25={valid_stats['p25']}  "
              f"median={valid_stats['median']}  p75={valid_stats['p75']}  "
              f"max={valid_stats['max']})")
        print(f"  min_train_drawings_per_epoch={used}  "
              f"optimizer_updates={plan.optimizer_updates}  "
              f"warmup_steps={effective_warmup}/{warmup_steps} (effective/configured)")
        print()

    return all_viable


def main() -> int:
    args = parse_args()
    config = compose_training_config(args.config, experiment=args.experiment)
    if args.data_root:
        config["data"]["dataset"]["root"] = args.data_root
    if args.limit_train_batches is not None:
        config["trainer"]["training"]["limit_train_batches"] = args.limit_train_batches

    all_viable = _report_stages(config, min_examples=args.min_examples)
    if not all_viable:
        print("ERROR: One or more stages cannot meet the minimum training size.")
        return 1
    print("All stages meet the minimum training size.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
