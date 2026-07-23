"""Framework-neutral enforcement for the Phase-11 Modal cost envelope."""

from __future__ import annotations

from typing import Any, Mapping


def validate_phase11_evaluation_budget(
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
    """Refuse the Phase-11 dev screen unless its exact bounded scope is open."""

    cost_gate = protocol["cost_gate"]
    if not cost_gate.get("modal_evaluation_authorized", False):
        raise RuntimeError(
            "Phase-11 Modal evaluation is on hold: "
            "modal_evaluation_authorized=false"
        )
    stage = cost_gate.get("authorized_evaluation_stage")
    scope = cost_gate.get("evaluation_authorization_scope") or {}
    if stage not in {
        "reused_phase10_dev_screen",
        "matched_no_kl_control_postmortem",
    } or scope.get("stage") != stage:
        raise RuntimeError("Phase-11 evaluation authorization scope is invalid")
    stage2b = protocol.get("stage2b_result", {})
    if stage2b.get("status") != "passed":
        raise RuntimeError("Phase-11 dev screen requires a passing Stage 2b gate")

    if stage == "reused_phase10_dev_screen":
        expected_checkpoint = stage2b.get("candidate_run_dir")
        attempt_history_key = "evaluation_attempt_history"
    else:
        expected_checkpoint = protocol["historical_matched_control"]["run_dir"]
        attempt_history_key = "matched_control_evaluation_attempt_history"

    expected = {
        "checkpoint_run_dir": expected_checkpoint,
        "checkpoint_iteration": 35,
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
        name: {"actual": actual[name], "expected": expected[name]}
        for name in expected
        if actual[name] != expected[name]
    }
    if mismatches:
        raise ValueError(f"Phase-11 frozen evaluation settings differ: {mismatches}")
    scope_mismatches = {
        name: {"authorized": scope.get(name), "expected": expected[name]}
        for name in expected
        if scope.get(name) != expected[name]
    }
    if scope_mismatches:
        raise ValueError(
            "Phase-11 evaluation authorization has the wrong settings: "
            f"{scope_mismatches}"
        )

    maximum_seconds = int(scope.get("evaluation_subprocess_cap_seconds", -1))
    maximum_gpu_minutes = float(scope.get("maximum_evaluation_gpu_minutes", -1))
    if maximum_seconds != 600 or maximum_gpu_minutes != 20:
        raise ValueError("Phase-11 dev screen must retain its 600-second/20-minute cap")
    if max_eval_seconds > maximum_seconds:
        raise ValueError(
            f"Phase-11 dev screen max_eval_seconds cannot exceed {maximum_seconds}"
        )
    if max_eval_seconds * 2 / 60 > maximum_gpu_minutes:
        raise ValueError("Phase-11 dev screen exceeds its A10 GPU-minute cap")
    attempts = cost_gate.get(attempt_history_key, [])
    maximum_attempts = int(scope.get("maximum_stage_attempts", -1))
    if maximum_attempts not in {1, 2} or len(attempts) >= maximum_attempts:
        raise RuntimeError("Phase-11 dev screen has no authorized attempt remaining")
    consumed_gpu_minutes = sum(
        float(attempt["evaluation_gpu_minutes_upper_bound"])
        for attempt in attempts
    )
    maximum_cumulative_gpu_minutes = float(
        scope.get("maximum_cumulative_evaluation_gpu_minutes", maximum_gpu_minutes)
    )
    if consumed_gpu_minutes + max_eval_seconds * 2 / 60 > maximum_cumulative_gpu_minutes:
        raise ValueError(
            "Phase-11 dev screen would exceed its cumulative A10 GPU-minute cap"
        )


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
    resume_run_dir: str = "",
) -> None:
    """Refuse Phase-11 training outside an explicitly authorized stage."""

    cost_gate = protocol["cost_gate"]
    if not cost_gate["modal_run_authorized"]:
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
        "max_tokens_per_gpu": (max_tokens_per_gpu, shared["max_tokens_per_gpu"]),
    }
    mismatches = {
        name: {"actual": actual, "expected": expected}
        for name, (actual, expected) in fixed.items()
        if actual != expected
    }
    if mismatches:
        raise ValueError(f"Phase-11 frozen training settings differ: {mismatches}")

    stage = cost_gate.get("authorized_stage")
    scope = cost_gate.get("authorization_scope") or {}
    if scope.get("stage") != stage:
        raise RuntimeError(
            "Phase-11 authorization scope does not name the authorized stage"
        )
    if scope.get("evaluation_authorized") is not False:
        raise ValueError("Phase-11 evaluation must remain unauthorized during training")

    if stage == "single_actor_update_preflight":
        expected = {
            "num_rollout": 2,
            "critic_only_steps": 0,
            "rollout_batch_size": 48,
        }
        maximum_seconds = int(scope.get("training_subprocess_cap_seconds", -1))
        maximum_gpu_minutes = float(scope.get("maximum_training_gpu_minutes", -1))
        if maximum_seconds != 1200 or maximum_gpu_minutes != 80:
            raise ValueError("Phase-11 preflight must retain its 1200-second/80-minute cap")
        if resume_run_dir:
            raise ValueError("Phase-11 preflight cannot resume a prior run")
        if scope.get("full_training_authorized") is not False:
            raise ValueError("Phase-11 full training must remain unauthorized")
        attempts = cost_gate.get("attempt_history", [])
        maximum_attempts = int(scope.get("maximum_preflight_attempts", 1))
        if len(attempts) >= maximum_attempts:
            raise RuntimeError("Phase-11 preflight has exhausted its authorized attempts")
        consumed = sum(
            float(attempt["training_gpu_minutes_upper_bound"])
            for attempt in attempts
        )
        if attempts:
            retry_cap = int(scope.get("retry_training_subprocess_cap_seconds", -1))
            if max_run_seconds > retry_cap:
                raise ValueError(
                    f"Phase-11 retry max_run_seconds cannot exceed {retry_cap}"
                )
        if (
            max_run_seconds <= maximum_seconds
            and consumed + max_run_seconds * 4 / 60 > maximum_gpu_minutes
        ):
            raise ValueError(
                "Phase-11 preflight would exceed its cumulative 80 A10 GPU-minute cap"
            )
    elif stage == "matched_update12_gate":
        expected = {
            "num_rollout": 13,
            "critic_only_steps": 12,
            "rollout_batch_size": 48,
        }
        maximum_seconds = int(scope.get("training_subprocess_cap_seconds", -1))
        maximum_gpu_minutes = float(scope.get("maximum_training_gpu_minutes", -1))
        if maximum_seconds != 2400 or maximum_gpu_minutes != 160:
            raise ValueError("Phase-11 update-12 gate must retain its 2400-second/160-minute cap")
        if resume_run_dir:
            raise ValueError("Phase-11 update-12 gate must start from the frozen warm start")
        if protocol.get("preflight_result", {}).get("status") != "passed":
            raise RuntimeError("Phase-11 update-12 gate requires a passing preflight")
        if scope.get("continuation_authorized") is not False:
            raise ValueError("Phase-11 continuation must remain unauthorized at update-12 gate")
        attempts = cost_gate.get("stage2a_attempt_history", [])
        maximum_attempts = int(scope.get("maximum_stage_attempts", -1))
        if maximum_attempts != 1 or len(attempts) >= maximum_attempts:
            raise RuntimeError("Phase-11 update-12 gate has no authorized attempt remaining")
        consumed = sum(
            float(attempt["training_gpu_minutes_upper_bound"])
            for attempt in attempts
        )
        if (
            max_run_seconds <= maximum_seconds
            and consumed + max_run_seconds * 4 / 60 > maximum_gpu_minutes
        ):
            raise ValueError(
                "Phase-11 update-12 gate would exceed its cumulative GPU-minute cap"
            )
    elif stage == "resume_candidate_to_update35":
        expected = {
            "num_rollout": 36,
            "critic_only_steps": 12,
            "rollout_batch_size": 48,
        }
        maximum_seconds = int(scope.get("training_subprocess_cap_seconds", -1))
        maximum_gpu_minutes = float(scope.get("maximum_training_gpu_minutes", -1))
        if maximum_seconds != 3600 or maximum_gpu_minutes != 240:
            raise ValueError("Phase-11 continuation must retain its 3600-second/240-minute cap")
        stage2a = protocol.get("stage2a_result", {})
        if stage2a.get("status") != "passed" or not stage2a.get(
            "strict_update12_tensor_audit_passed"
        ):
            raise RuntimeError("Phase-11 continuation requires the strict update-12 gate")
        expected_resume = stage2a.get("candidate_run_dir")
        if not resume_run_dir or resume_run_dir != expected_resume:
            raise ValueError(
                "Phase-11 continuation must resume the audited stage-2a candidate"
            )
        if scope.get("continuation_authorized") is not True:
            raise ValueError("Phase-11 continuation authorization is missing")
        attempts = cost_gate.get("stage2b_attempt_history", [])
        maximum_attempts = int(scope.get("maximum_stage_attempts", -1))
        if maximum_attempts != 1 or len(attempts) >= maximum_attempts:
            raise RuntimeError("Phase-11 continuation has no authorized attempt remaining")
        consumed = sum(
            float(attempt["training_gpu_minutes_upper_bound"])
            for attempt in attempts
        )
        if (
            max_run_seconds <= maximum_seconds
            and consumed + max_run_seconds * 4 / 60 > maximum_gpu_minutes
        ):
            raise ValueError(
                "Phase-11 continuation would exceed its cumulative GPU-minute cap"
            )
    else:
        raise RuntimeError(f"Phase-11 authorized stage is unsupported: {stage!r}")

    actual_schedule = {
        "num_rollout": num_rollout,
        "critic_only_steps": critic_only_steps,
        "rollout_batch_size": rollout_batch_size,
    }
    schedule_mismatches = {
        name: {"actual": actual_schedule[name], "expected": expected[name]}
        for name in expected
        if actual_schedule[name] != expected[name]
    }
    if schedule_mismatches:
        raise ValueError(
            f"Phase-11 {stage} schedule differs from authorization: {schedule_mismatches}"
        )
    scope_schedule_mismatches = {
        name: {"authorized": scope.get(name), "expected": expected[name]}
        for name in expected
        if scope.get(name) != expected[name]
    }
    if scope_schedule_mismatches:
        raise ValueError(
            "Phase-11 authorization scope has the wrong schedule: "
            f"{scope_schedule_mismatches}"
        )
    if max_run_seconds > maximum_seconds:
        raise ValueError(
            f"Phase-11 {stage} max_run_seconds cannot exceed {maximum_seconds}"
        )
    if max_run_seconds * 4 / 60 > maximum_gpu_minutes:
        raise ValueError(f"Phase-11 {stage} exceeds its A10 GPU-minute cap")
