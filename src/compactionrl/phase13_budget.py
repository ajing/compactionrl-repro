"""Fail-closed budget validation for the Phase-13 mechanism probe."""

from __future__ import annotations

from typing import Any, Mapping


def validate_phase13_training_budget(
    protocol: Mapping[str, Any],
    *,
    seed: int,
    rollout_seed: int,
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
    """Allow only the frozen two-update continuation after the live probe."""

    gate = protocol["cost_gate"]
    if not gate.get("modal_training_authorized", False):
        raise RuntimeError("Phase-13 Modal training is on hold")
    history = gate.get("training_attempt_history") or []
    if len(history) != 1 or history[0].get("mechanism_audit_passed") is not True:
        raise RuntimeError(
            "Phase-13 continuation requires exactly one passing mechanism probe"
        )

    expected = protocol["continuation_training_settings"]
    actual = {
        "seed": seed,
        "rollout_seed": rollout_seed,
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
        raise ValueError(f"Phase-13 frozen training settings differ: {mismatches}")

    scope = gate.get("training_authorization_scope") or {}
    if scope.get("stage") != "two_update_quality_pilot":
        raise ValueError("Phase-13 training authorization stage is invalid")
    if scope.get("effective_updates") != 2:
        raise ValueError("Phase-13 continuation must remain exactly two effective updates")
    if int(scope.get("maximum_attempts", -1)) != 1:
        raise ValueError("Phase-13 continuation must remain single-attempt")
    if max_run_seconds * 4 / 60 > float(scope.get("maximum_gpu_minutes", -1)):
        raise ValueError("Phase-13 continuation exceeds its 4xA10 GPU-minute cap")
