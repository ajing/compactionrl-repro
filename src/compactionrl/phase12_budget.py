"""Fail-closed budget and scope validation for the Phase-12 KL pilot."""

from __future__ import annotations

from typing import Any, Mapping


def validate_phase12_training_budget(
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
    """Allow only the frozen three-update continuation from update 35."""

    gate = protocol["cost_gate"]
    if not gate.get("modal_training_authorized", False):
        raise RuntimeError("Phase-12 Modal training is on hold")
    scope = gate.get("training_authorization_scope") or {}
    candidate = protocol["candidate"]
    shared = protocol["shared_training"]
    expected = {
        "seed": shared["training_seed"],
        "rollout_seed": shared["rollout_seed"],
        "num_rollout": 39,
        "critic_only_steps": 12,
        "rollout_batch_size": 48,
        "actor_lr": shared["actor_lr"],
        "critic_lr": shared["critic_lr"],
        "kl_loss_coef": candidate["kl_loss_coefficient"],
        "kl_loss_type": candidate["kl_loss_type"],
        "max_tokens_per_gpu": shared["max_tokens_per_gpu"],
        "resume_run_dir": candidate["resume_run_dir"],
    }
    actual = {
        "seed": seed,
        "rollout_seed": rollout_seed,
        "num_rollout": num_rollout,
        "critic_only_steps": critic_only_steps,
        "rollout_batch_size": rollout_batch_size,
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
        raise ValueError(f"Phase-12 frozen training settings differ: {mismatches}")
    if scope.get("stage") != "three_update_kl003_pilot":
        raise ValueError("Phase-12 training authorization stage is invalid")
    if scope.get("effective_updates") != 3:
        raise ValueError("Phase-12 pilot must remain exactly three effective updates")
    attempts = gate.get("training_attempt_history", [])
    if len(attempts) >= 2:
        raise RuntimeError("Phase-12 pilot has no authorized training attempt remaining")
    expected_seconds = 420 if not attempts else 780
    expected_gpu_minutes = 28 if not attempts else 52
    maximum_seconds = int(scope.get("training_subprocess_cap_seconds", -1))
    maximum_gpu_minutes = float(scope.get("maximum_training_gpu_minutes", -1))
    if (
        maximum_seconds != expected_seconds
        or maximum_gpu_minutes != expected_gpu_minutes
    ):
        raise ValueError(
            "Phase-12 pilot does not retain its attempt-specific cost cap"
        )
    if max_run_seconds > maximum_seconds:
        raise ValueError(
            f"Phase-12 max_run_seconds cannot exceed {maximum_seconds}"
        )
    if max_run_seconds * 4 / 60 > maximum_gpu_minutes:
        raise ValueError("Phase-12 pilot exceeds its 4xA10 GPU-minute cap")
    consumed_gpu_minutes = sum(
        float(attempt["training_gpu_minutes_upper_bound"])
        for attempt in attempts
    )
    maximum_cumulative_gpu_minutes = float(
        scope.get("maximum_cumulative_training_gpu_minutes", -1)
    )
    if maximum_cumulative_gpu_minutes != 80:
        raise ValueError("Phase-12 pilot must retain its 80-GPU-minute cumulative cap")
    if (
        consumed_gpu_minutes + max_run_seconds * 4 / 60
        > maximum_cumulative_gpu_minutes
    ):
        raise ValueError("Phase-12 pilot exceeds its cumulative GPU-minute cap")
    if gate.get("modal_evaluation_authorized", False):
        raise ValueError("Phase-12 evaluation must remain closed during training")


def validate_phase12_evaluation_budget(
    protocol: Mapping[str, Any],
    *,
    checkpoint_run_dir: str,
    checkpoint_iteration: int,
    arm: str,
    split: str,
    num_tasks: int,
    deterministic_rollout: bool,
    rollout_seed: int,
    full_context: bool,
    plan_schema_hint: bool,
    plan_example_hint: bool,
    task_type: str,
    dataset_name: str,
    max_eval_seconds: int,
) -> None:
    """Allow one exact Phase-10-dev screen only after the pilot passes."""

    gate = protocol["cost_gate"]
    if not gate.get("modal_evaluation_authorized", False):
        raise RuntimeError("Phase-12 Modal evaluation is on hold")
    result = protocol.get("training_result", {})
    if result.get("status") != "passed":
        raise RuntimeError("Phase-12 evaluation requires a passing training gate")
    scope = gate.get("evaluation_authorization_scope") or {}
    expected = {
        "checkpoint_run_dir": result.get("candidate_run_dir"),
        "checkpoint_iteration": 38,
        "arm": "full",
        "split": "dev",
        "num_tasks": 60,
        "deterministic_rollout": True,
        "rollout_seed": 42,
        "full_context": False,
        "plan_schema_hint": False,
        "plan_example_hint": True,
        "task_type": "ordered_plan",
        "dataset_name": "synthetic_phase10",
    }
    actual = {
        "checkpoint_run_dir": checkpoint_run_dir,
        "checkpoint_iteration": checkpoint_iteration,
        "arm": arm,
        "split": split,
        "num_tasks": num_tasks,
        "deterministic_rollout": deterministic_rollout,
        "rollout_seed": rollout_seed,
        "full_context": full_context,
        "plan_schema_hint": plan_schema_hint,
        "plan_example_hint": plan_example_hint,
        "task_type": task_type,
        "dataset_name": dataset_name,
    }
    mismatches = {
        key: {"actual": actual[key], "expected": value}
        for key, value in expected.items()
        if actual[key] != value
    }
    if mismatches:
        raise ValueError(f"Phase-12 frozen evaluation settings differ: {mismatches}")
    scope_mismatches = {
        key: {"authorized": scope.get(key), "expected": value}
        for key, value in expected.items()
        if scope.get(key) != value
    }
    if scope_mismatches:
        raise ValueError(
            f"Phase-12 evaluation authorization differs: {scope_mismatches}"
        )
    maximum_seconds = int(scope.get("evaluation_subprocess_cap_seconds", -1))
    maximum_gpu_minutes = float(scope.get("maximum_evaluation_gpu_minutes", -1))
    if maximum_seconds != 450 or maximum_gpu_minutes != 15:
        raise ValueError("Phase-12 evaluation must retain its 450-second/15-GPU-minute cap")
    if max_eval_seconds > maximum_seconds:
        raise ValueError(
            f"Phase-12 max_eval_seconds cannot exceed {maximum_seconds}"
        )
    if max_eval_seconds * 2 / 60 > maximum_gpu_minutes:
        raise ValueError("Phase-12 evaluation exceeds its 2xA10 GPU-minute cap")
    if gate.get("evaluation_attempt_history"):
        raise RuntimeError("Phase-12 evaluation has no authorized attempt remaining")
