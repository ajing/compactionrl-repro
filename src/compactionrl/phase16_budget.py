"""Fail-closed budget validation for the Phase-16 mechanism probe."""

from __future__ import annotations

from typing import Any, Mapping


def validate_phase16_training_budget(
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
    gate = protocol["cost_gate"]
    if not gate.get("modal_training_authorized", False):
        raise RuntimeError("Phase-16 Modal training is on hold")
    if gate.get("training_attempt_history"):
        raise RuntimeError("Phase-16 mechanism probe has no attempt remaining")
    if int(gate.get("maximum_attempts", -1)) != 1:
        raise ValueError("Phase-16 mechanism probe permits exactly one attempt")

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
        raise ValueError(f"Phase-16 frozen training settings differ: {mismatches}")
    if max_run_seconds * 4 / 60 > float(gate.get("maximum_gpu_minutes", -1)):
        raise ValueError("Phase-16 mechanism probe exceeds its 4xA10 GPU-minute cap")


def validate_phase16_evaluation_budget(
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
    """Allow one frozen actor-only diagnostic after a passing mechanism probe."""

    gate = protocol["cost_gate"]
    if not gate.get("modal_evaluation_authorized", False):
        raise RuntimeError("Phase-16 Modal evaluation is on hold")
    result = protocol.get("live_result") or {}
    if result.get("mechanism_status") != "passed":
        raise RuntimeError("Phase-16 diagnostic requires a passing mechanism gate")
    if result.get("actor_checkpoint_complete") is not True:
        raise RuntimeError("Phase-16 diagnostic requires a complete actor checkpoint")
    if gate.get("evaluation_attempt_history"):
        raise RuntimeError("Phase-16 diagnostic has no attempt remaining")

    expected = protocol["frozen_diagnostic_settings"]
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
        raise ValueError(f"Phase-16 frozen diagnostic settings differ: {mismatches}")
    scope = gate.get("evaluation_authorization_scope") or {}
    if scope.get("stage") != "actor_only_frozen_dev_diagnostic":
        raise ValueError("Phase-16 evaluation authorization stage is invalid")
    if int(scope.get("maximum_attempts", -1)) != 1:
        raise ValueError("Phase-16 diagnostic must remain single-attempt")
    if max_eval_seconds * 2 / 60 > float(scope.get("maximum_gpu_minutes", -1)):
        raise ValueError("Phase-16 diagnostic exceeds its 2xA10 GPU-minute cap")
