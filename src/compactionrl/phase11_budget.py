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

    cost_gate = protocol["cost_gate"]
    if not cost_gate["modal_run_authorized"]:
        raise RuntimeError("Phase-11 Modal training is on hold: modal_run_authorized=false")

    authorized_stage = cost_gate.get("authorized_stage")
    authorization_scope = cost_gate.get("authorization_scope", {})
    if authorized_stage != "single_actor_update_preflight":
        raise RuntimeError(
            "Phase-11 authorization is not scoped to single_actor_update_preflight"
        )
    authorized_schedule = {
        "num_rollout": num_rollout,
        "critic_only_steps": critic_only_steps,
        "rollout_batch_size": rollout_batch_size,
        "training_subprocess_cap_seconds": max_run_seconds,
    }
    for name, actual in authorized_schedule.items():
        authorized = authorization_scope.get(name)
        if name == "training_subprocess_cap_seconds":
            if authorized is None or actual > authorized:
                raise ValueError(
                    "Phase-11 preflight exceeds its authorized training time cap"
                )
        elif actual != authorized:
            raise ValueError(
                f"Phase-11 preflight {name}={actual!r} differs from "
                f"authorized value {authorized!r}"
            )
    if authorization_scope.get("maximum_training_gpu_minutes") != 80:
        raise ValueError("Phase-11 preflight must retain the 80 A10 GPU-minute cap")
    if authorization_scope.get("full_training_authorized") is not False:
        raise ValueError("Phase-11 full training must remain unauthorized")
    if authorization_scope.get("evaluation_authorized") is not False:
        raise ValueError("Phase-11 evaluation must remain unauthorized")

    attempts = cost_gate.get("attempt_history", [])
    maximum_attempts = authorization_scope.get("maximum_preflight_attempts", 1)
    if len(attempts) >= maximum_attempts:
        raise RuntimeError("Phase-11 preflight has exhausted its authorized attempts")
    consumed_gpu_minutes = sum(
        float(attempt["training_gpu_minutes_upper_bound"])
        for attempt in attempts
    )
    projected_gpu_minutes = consumed_gpu_minutes + max_run_seconds * 4 / 60
    maximum_gpu_minutes = float(
        authorization_scope["maximum_training_gpu_minutes"]
    )
    if projected_gpu_minutes > maximum_gpu_minutes:
        raise ValueError(
            "Phase-11 preflight would exceed its cumulative 80 A10 GPU-minute cap: "
            f"projected={projected_gpu_minutes:.6f}"
        )
    if attempts:
        retry_cap = authorization_scope.get("retry_training_subprocess_cap_seconds")
        if retry_cap is None or max_run_seconds > retry_cap:
            raise ValueError(
                f"Phase-11 retry max_run_seconds cannot exceed {retry_cap}"
            )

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
    else:
        raise ValueError("Current Phase-11 authorization permits only the 2-batch preflight")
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
