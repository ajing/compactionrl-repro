"""Framework-neutral enforcement for the Phase-11 Modal cost envelope."""

from __future__ import annotations

from typing import Any, Mapping


def validate_phase11_training_budget(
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
) -> None:
    """Refuse Phase-11 training outside the recorded schedule and time caps."""

    if not protocol["cost_gate"]["modal_run_authorized"]:
        raise RuntimeError("Phase-11 Modal training is on hold: modal_run_authorized=false")

    shared = protocol["shared_training"]
    candidate = protocol["candidate"]
    fixed = {
        "seed": (seed, shared["training_seed"]),
        "rollout_seed": (rollout_seed, shared["rollout_seed"]),
        "rollout_batch_size": (rollout_batch_size, shared["rollout_batch_size"]),
        "actor_lr": (actor_lr, shared["actor_lr"]),
        "critic_lr": (critic_lr, shared["critic_lr"]),
        "kl_loss_coef": (kl_loss_coef, candidate["kl_loss_coefficient"]),
        "kl_loss_type": (kl_loss_type, candidate["kl_loss_type"]),
        "max_tokens_per_gpu": (
            max_tokens_per_gpu,
            shared["max_tokens_per_gpu"],
        ),
    }
    mismatches = {
        name: {"actual": actual, "expected": expected}
        for name, (actual, expected) in fixed.items()
        if actual != expected
    }
    if mismatches:
        raise ValueError(f"Phase-11 frozen training settings differ: {mismatches}")

    if num_rollout == 2:
        expected_critic_only_steps = 0
        maximum_seconds = 1200
    elif num_rollout == shared["total_updates"]:
        expected_critic_only_steps = shared["critic_only_updates"]
        maximum_seconds = 6000
    else:
        raise ValueError("Phase-11 permits only the 2-batch preflight or 36-update run")
    if critic_only_steps != expected_critic_only_steps:
        raise ValueError(
            f"Phase-11 critic_only_steps must be {expected_critic_only_steps} "
            f"for num_rollout={num_rollout}"
        )
    if max_run_seconds > maximum_seconds:
        raise ValueError(
            f"Phase-11 max_run_seconds cannot exceed {maximum_seconds} "
            f"for num_rollout={num_rollout}"
        )
