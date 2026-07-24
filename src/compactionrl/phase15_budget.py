"""Fail-closed budget validation for the Phase-15 mechanism closure."""

from __future__ import annotations

from typing import Any, Mapping


def validate_phase15_training_budget(
    protocol: Mapping[str, Any],
    *,
    seed: int,
    rollout_seed: int,
    deterministic_rollout: bool,
    deterministic_training: bool,
    num_rollout: int,
    critic_only_steps: int,
    rollout_batch_size: int,
    max_run_seconds: int,
    actor_lr: float,
    critic_lr: float,
    kl_loss_coef: float,
    kl_loss_type: str,
    max_tokens_per_gpu: int,
    resume_run_dir: str,
) -> None:
    """Allow exactly one logger-repaired update from the frozen checkpoint."""

    gate = protocol["cost_gate"]
    if not gate.get("modal_training_authorized", False):
        raise RuntimeError("Phase-15 Modal training is on hold")
    history = gate.get("training_attempt_history") or []
    if history:
        raise RuntimeError("Phase-15 mechanism closure has no attempt remaining")
    if int(gate.get("maximum_attempts", -1)) != 1:
        raise ValueError("Phase-15 mechanism closure permits exactly one attempt")

    expected = protocol["frozen_training_settings"]
    actual = {
        "seed": seed,
        "rollout_seed": rollout_seed,
        "deterministic_rollout": deterministic_rollout,
        "deterministic_training": deterministic_training,
        "num_rollout": num_rollout,
        "critic_only_steps": critic_only_steps,
        "rollout_batch_size": rollout_batch_size,
        "max_run_seconds": max_run_seconds,
        "actor_lr": actor_lr,
        "critic_lr": critic_lr,
        "kl_loss_coef": kl_loss_coef,
        "kl_loss_type": kl_loss_type,
        "max_tokens_per_gpu": max_tokens_per_gpu,
        "resume_run_dir": resume_run_dir,
    }
    mismatches = {
        key: {"actual": actual[key], "expected": value}
        for key, value in expected.items()
        if actual[key] != value
    }
    if mismatches:
        raise ValueError(f"Phase-15 frozen training settings differ: {mismatches}")
    if max_run_seconds * 4 / 60 > float(gate.get("maximum_gpu_minutes", -1)):
        raise ValueError("Phase-15 mechanism closure exceeds its 4xA10 GPU-minute cap")
