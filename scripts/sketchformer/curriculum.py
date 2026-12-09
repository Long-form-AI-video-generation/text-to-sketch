"""Length curriculum contracts for long-sequence Sketchformer fine-tuning."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
from typing import Any, Mapping

import torch
from torch.utils.data import DataLoader

from scripts.sketchformer.config import batch_limit


@dataclass(frozen=True)
class CurriculumStage:
    name: str
    max_length: int
    epochs: int
    learning_rate: float
    trainable: str = "all"


def parse_curriculum(
    trainer_config: Mapping[str, Any],
    *,
    default_max_length: int,
) -> list[CurriculumStage]:
    """Parse configured stages or return one conventional all-model stage."""

    curriculum = trainer_config.get("curriculum", {})
    if not bool(curriculum.get("enabled", False)):
        training = trainer_config.get("training", {})
        return [
            CurriculumStage(
                name="full",
                max_length=int(default_max_length),
                epochs=int(training.get("max_epochs", 1)),
                learning_rate=float("nan"),
                trainable="all",
            )
        ]

    raw_stages = curriculum.get("stages", [])
    if not raw_stages:
        raise ValueError("trainer.curriculum.enabled requires at least one stage")
    stages = [
        CurriculumStage(
            name=str(stage.get("name", f"stage-{index + 1}")),
            max_length=int(stage["max_length"]),
            epochs=int(stage["epochs"]),
            learning_rate=float(stage["learning_rate"]),
            trainable=str(stage.get("trainable", "all")),
        )
        for index, stage in enumerate(raw_stages)
    ]
    previous_length = 0
    for stage in stages:
        if stage.max_length <= previous_length:
            raise ValueError("curriculum max_length values must increase strictly")
        if stage.max_length > default_max_length:
            raise ValueError("curriculum stage exceeds model/data max_length")
        if stage.epochs <= 0 or stage.learning_rate <= 0:
            raise ValueError("curriculum epochs and learning_rate must be positive")
        if stage.trainable not in {"expander", "decoder", "all"}:
            raise ValueError("curriculum trainable must be expander, decoder, or all")
        previous_length = stage.max_length
    if stages[-1].max_length != default_max_length:
        raise ValueError("final curriculum stage must reach configured max_length")
    return stages


def set_trainable_scope(model: torch.nn.Module, scope: str) -> int:
    """Freeze model parameters outside the configured curriculum scope."""

    if scope not in {"expander", "decoder", "all"}:
        raise ValueError("scope must be expander, decoder, or all")
    for parameter in model.parameters():
        parameter.requires_grad = scope == "all"
    if scope == "expander":
        _set_module_trainable(model.latent_expander)
    elif scope == "decoder":
        for module_name in (
            "target_embedding",
            "latent_expander",
            "decoder",
            "reconstruction_head",
        ):
            module = getattr(model, module_name, None)
            if module is not None:
                _set_module_trainable(module)
    count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    if count == 0:
        raise ValueError(f"curriculum scope {scope!r} selected no trainable parameters")
    return count


def resume_epoch_for_stage(
    stages: list[CurriculumStage],
    stage_index: int,
    completed_epochs: int,
) -> int:
    """Return the first local epoch to run for a resumed curriculum stage."""

    if stage_index < 0 or stage_index >= len(stages):
        raise IndexError("stage_index is outside the curriculum")
    before = sum(stage.epochs for stage in stages[:stage_index])
    return min(stages[stage_index].epochs, max(0, int(completed_epochs) - before))


@dataclass
class UpdateGroup:
    """Close a group at its budget threshold or at the last batch of an epoch."""

    target: int
    units: int = 0

    def add(self, units: int, *, is_last: bool) -> int:
        self.units += units
        if self.units < self.target and not is_last:
            return 0
        group_units, self.units = self.units, 0
        return group_units


@dataclass(frozen=True)
class StagePlan:
    batches_per_epoch: int
    optimizer_updates: int
    min_drawings_per_epoch: int | None = None


def plan_stage(
    loader: DataLoader,
    *,
    epochs: int,
    accumulate: int,
    target_tokens: int,
    limit_train: int | float | None,
    count_drawings: bool = False,
) -> StagePlan:
    """Plan updates from the same epoch batches and input lengths used by training."""
    batches = max(0, min(len(loader), batch_limit(loader, limit_train)))
    if not batches or epochs <= 0:
        return StagePlan(0, 0, 0 if count_drawings else None)

    accumulate = max(1, accumulate)
    if target_tokens <= 0 and not count_drawings:
        return StagePlan(batches, ((batches + accumulate - 1) // accumulate) * epochs)

    lengths = loader.dataset.lengths if target_tokens > 0 else None
    updates = 0
    min_drawings = len(loader.dataset) if count_drawings else None
    for epoch in range(epochs):
        group = UpdateGroup(target_tokens if lengths is not None else accumulate)
        drawings = 0
        for batch_number, indices in enumerate(
            islice(loader.batch_sampler.batches_for_epoch(epoch), batches), start=1
        ):
            drawings += len(indices)
            units = sum(lengths[i] for i in indices) if lengths is not None else 1
            if group.add(units, is_last=batch_number == batches):
                updates += 1
        if min_drawings is not None:
            min_drawings = min(min_drawings, drawings)
    return StagePlan(batches, updates, min_drawings)


def clamp_warmup(configured_warmup: int, stage_updates: int) -> int:
    """Return warmup steps clamped to at most 80 % of available stage updates.

    A warmup that exceeds the stage length means the model never reaches
    the target learning rate.  This helper silently reduces warmup so the
    cosine-decay phase gets at least 20 % of the stage.
    """
    if stage_updates <= 0:
        return 0
    return min(configured_warmup, stage_updates * 4 // 5)


def _set_module_trainable(module: torch.nn.Module) -> None:
    for parameter in module.parameters():
        parameter.requires_grad = True
