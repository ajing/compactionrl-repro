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


def validate_phase13_evaluation_budget(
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
    """Allow one exact frozen Phase-10-dev quality screen."""

    gate = protocol["cost_gate"]
    if not gate.get("modal_evaluation_authorized", False):
        raise RuntimeError("Phase-13 Modal evaluation is on hold")
    continuation = protocol.get("continuation_result") or {}
    if continuation.get("status") != "passed":
        raise RuntimeError("Phase-13 evaluation requires a passing continuation")
    if gate.get("evaluation_attempt_history"):
        raise RuntimeError("Phase-13 evaluation has no attempt remaining")

    expected = {
        "checkpoint_run_dir": continuation["run_dir"],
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
        "max_eval_seconds": 450,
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
        "max_eval_seconds": max_eval_seconds,
    }
    mismatches = {
        key: {"actual": actual[key], "expected": value}
        for key, value in expected.items()
        if actual[key] != value
    }
    if mismatches:
        raise ValueError(f"Phase-13 frozen evaluation settings differ: {mismatches}")
    scope = gate.get("evaluation_authorization_scope") or {}
    if scope.get("stage") != "frozen_phase10_dev_screen":
        raise ValueError("Phase-13 evaluation authorization stage is invalid")
    if max_eval_seconds * 2 / 60 > float(scope.get("maximum_gpu_minutes", -1)):
        raise ValueError("Phase-13 evaluation exceeds its 2xA10 GPU-minute cap")
