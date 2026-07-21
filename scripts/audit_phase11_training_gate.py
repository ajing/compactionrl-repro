#!/usr/bin/env python3
"""Compose the Phase-11 matched-update-12 evidence into one fail-closed gate."""

from __future__ import annotations

import math
from typing import Any, Mapping


def audit_stage2a_gate(
    run_result: Mapping[str, Any],
    curve: Mapping[str, Any],
    value: Mapping[str, Any],
    fidelity: Mapping[str, Any],
    e2e: Mapping[str, Any],
    trajectories: Mapping[str, Any],
    strict_intervention: Mapping[str, Any],
    *,
    objective_tolerance: float = 1e-6,
) -> dict[str, Any]:
    """Require every Stage-2a invariant before continuation can be considered."""

    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: Any) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    curve_rows = list(curve.get("curve") or [])
    curve_updates = [int(row.get("update", -1)) for row in curve_rows]
    check(
        "exact_updates_0_through_12_completed",
        int(curve.get("updates", -1)) == 13 and curve_updates == list(range(13)),
        {"reported_updates": curve.get("updates"), "updates": curve_updates},
    )

    run_value = (value.get("arms") or {}).get("run") or {}
    actor_updates = int(run_value.get("actor_update_count", -1))
    critic_updates = int(run_value.get("critic_update_count", -1))
    check(
        "exact_optimizer_update_counts",
        actor_updates == 1 and critic_updates == 26,
        {"actor": actor_updates, "critic": critic_updates},
    )

    actor_training = run_value.get("actor_training") or {}
    critic = run_value.get("critic") or {}
    actor_grad = actor_training.get("mean_grad_norm")
    critic_grad = critic.get("mean_grad_norm")
    gradients_ok = all(
        isinstance(value_, (int, float))
        and math.isfinite(float(value_))
        and float(value_) > 0
        for value_ in (actor_grad, critic_grad)
    )
    check(
        "actor_and_critic_gradients_finite_and_nonzero",
        gradients_ok,
        {"actor_mean_grad_norm": actor_grad, "critic_mean_grad_norm": critic_grad},
    )

    objective = actor_training.get("objective_parity") or {}
    residual = objective.get("max_abs_residual")
    check(
        "summary_kl_objective_parity",
        int(objective.get("checked_updates", -1)) == 1
        and isinstance(residual, (int, float))
        and math.isfinite(float(residual))
        and float(residual) <= objective_tolerance,
        objective,
    )

    fraction = actor_training.get("min_summary_kl_token_fraction")
    check(
        "summary_kl_fraction_finite_and_nonzero",
        isinstance(fraction, (int, float))
        and math.isfinite(float(fraction))
        and 0 < float(fraction) <= 1,
        {"minimum": fraction},
    )
    check("fidelity_reward_audit_passed", fidelity.get("passed") is True, fidelity)
    check(
        "runtime_e2e_audit_passed",
        e2e.get("passed") is True and not e2e.get("failed_checks"),
        {"passed": e2e.get("passed"), "failed_checks": e2e.get("failed_checks")},
    )
    check(
        "historical_control_prefix_trajectories_identical",
        trajectories.get("comparison_scope") == "candidate_prefix_of_base"
        and int(trajectories.get("updates", -1)) == 13
        and int(trajectories.get("logical_tasks", -1)) == 13 * 48
        and trajectories.get("all_task_streams_match") is True
        and trajectories.get("all_trajectories_match") is True,
        {
            "comparison_scope": trajectories.get("comparison_scope"),
            "updates": trajectories.get("updates"),
            "logical_tasks": trajectories.get("logical_tasks"),
            "all_task_streams_match": trajectories.get("all_task_streams_match"),
            "all_trajectories_match": trajectories.get("all_trajectories_match"),
        },
    )
    strict_summary = strict_intervention.get("summary") or {}
    check(
        "strict_update12_tensor_intervention_audit_passed",
        strict_intervention.get("passed") is True
        and not strict_intervention.get("failed_checks")
        and int(strict_summary.get("summary_kl_tokens", 0)) > 0,
        {
            "passed": strict_intervention.get("passed"),
            "failed_checks": strict_intervention.get("failed_checks"),
            "summary": strict_summary,
        },
    )

    failed = [item["name"] for item in checks if not item["passed"]]
    return {
        "schema_version": 1,
        "stage": "matched_update12_gate",
        "status": "passed" if not failed else "failed",
        "passed": not failed,
        "candidate_run_id": run_result.get("run_id"),
        "candidate_run_dir": run_result.get("run_dir"),
        "strict_update12_tensor_audit_passed": (
            "strict_update12_tensor_intervention_audit_passed" not in failed
        ),
        "next_stage_authorized": False,
        "evaluation_authorized": False,
        "failed_checks": failed,
        "checks": checks,
    }


def audit_stage2b_gate(
    run_result: Mapping[str, Any],
    curve: Mapping[str, Any],
    value: Mapping[str, Any],
    fidelity: Mapping[str, Any],
    e2e: Mapping[str, Any],
    task_stream: Mapping[str, Any],
    *,
    objective_tolerance: float = 1e-6,
) -> dict[str, Any]:
    """Require a complete, exact-resume continuation through update 35."""

    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: Any) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    check(
        "resume_started_at_update13",
        int(run_result.get("start_rollout_id", -1)) == 13
        and int(run_result.get("effective_num_rollout", -1)) == 23
        and bool(run_result.get("resume_run_dir")),
        {
            "start_rollout_id": run_result.get("start_rollout_id"),
            "effective_num_rollout": run_result.get("effective_num_rollout"),
            "resume_run_dir": run_result.get("resume_run_dir"),
        },
    )
    curve_rows = list(curve.get("curve") or [])
    curve_updates = [int(row.get("update", -1)) for row in curve_rows]
    check(
        "exact_updates_13_through_35_completed",
        int(curve.get("updates", -1)) == 23
        and curve_updates == list(range(13, 36)),
        {"reported_updates": curve.get("updates"), "updates": curve_updates},
    )
    run_value = (value.get("arms") or {}).get("run") or {}
    actor_updates = int(run_value.get("actor_update_count", -1))
    critic_updates = int(run_value.get("critic_update_count", -1))
    check(
        "continuation_optimizer_update_counts",
        actor_updates >= 5 and critic_updates == 46,
        {
            "continuation_actor": actor_updates,
            "total_actor_including_stage2a": actor_updates + 1,
            "continuation_critic": critic_updates,
            "total_critic_including_stage2a": critic_updates + 26,
        },
    )
    actor_training = run_value.get("actor_training") or {}
    critic = run_value.get("critic") or {}
    actor_grad = actor_training.get("mean_grad_norm")
    critic_grad = critic.get("mean_grad_norm")
    check(
        "continuation_gradients_finite_and_nonzero",
        all(
            isinstance(value_, (int, float))
            and math.isfinite(float(value_))
            and float(value_) > 0
            for value_ in (actor_grad, critic_grad)
        ),
        {"actor_mean_grad_norm": actor_grad, "critic_mean_grad_norm": critic_grad},
    )
    objective = actor_training.get("objective_parity") or {}
    residual = objective.get("max_abs_residual")
    check(
        "all_continuation_actor_updates_have_objective_parity",
        int(objective.get("checked_updates", -1)) == actor_updates
        and isinstance(residual, (int, float))
        and math.isfinite(float(residual))
        and float(residual) <= objective_tolerance,
        objective,
    )
    fraction = actor_training.get("min_summary_kl_token_fraction")
    check(
        "all_continuation_actor_updates_have_nonzero_summary_kl",
        isinstance(fraction, (int, float))
        and math.isfinite(float(fraction))
        and 0 < float(fraction) <= 1,
        {"minimum": fraction},
    )
    check("fidelity_reward_audit_passed", fidelity.get("passed") is True, fidelity)
    check(
        "final_runtime_e2e_audit_passed",
        e2e.get("passed") is True and not e2e.get("failed_checks"),
        {"passed": e2e.get("passed"), "failed_checks": e2e.get("failed_checks")},
    )
    check(
        "historical_control_task_stream_matches_updates13_through35",
        task_stream.get("comparison_scope")
        == "candidate_contiguous_subset_of_base"
        and int(task_stream.get("updates", -1)) == 23
        and int(task_stream.get("logical_tasks", -1)) == 23 * 48
        and task_stream.get("all_task_streams_match") is True,
        {
            "comparison_scope": task_stream.get("comparison_scope"),
            "updates": task_stream.get("updates"),
            "logical_tasks": task_stream.get("logical_tasks"),
            "all_task_streams_match": task_stream.get("all_task_streams_match"),
            "all_trajectories_match": task_stream.get("all_trajectories_match"),
        },
    )
    failed = [item["name"] for item in checks if not item["passed"]]
    return {
        "schema_version": 1,
        "stage": "resume_candidate_to_update35",
        "status": "passed" if not failed else "failed",
        "passed": not failed,
        "candidate_run_id": run_result.get("run_id"),
        "candidate_run_dir": run_result.get("run_dir"),
        "stage2a_run_dir": run_result.get("resume_run_dir"),
        "total_actor_optimizer_updates": actor_updates + 1,
        "total_critic_optimizer_updates": critic_updates + 26,
        "evaluation_authorized": False,
        "failed_checks": failed,
        "checks": checks,
    }
