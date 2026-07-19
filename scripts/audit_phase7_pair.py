#!/usr/bin/env python3
"""Audit one preregistered phase-7 task-reward/fidelity-reward pair."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping


def _check_passed(audit: Mapping[str, Any], name: str) -> bool:
    return any(
        item.get("name") == name and item.get("passed") is True
        for item in audit.get("checks", [])
    )


def _training_observations(
    protocol: Mapping[str, Any],
    curve: Mapping[str, Any],
    diagnostics: Mapping[str, Any],
    actor_audit: Mapping[str, Any],
    final_audit: Mapping[str, Any],
) -> dict[str, Any]:
    actor_start = int(protocol["shared_training"]["critic_only_updates"])
    actor_rows = [
        row for row in curve.get("curve", []) if int(row.get("update", -1)) >= actor_start
    ]
    values = diagnostics.get("arms", {}).get("run", {})
    return {
        "actor_phase_batches": len(actor_rows),
        "reward_bearing_actor_batches": sum(
            int(row.get("positive_logical_rollouts", 0)) > 0 for row in actor_rows
        ),
        "actor_optimizer_updates": int(values.get("actor_update_count", -1)),
        "critic_optimizer_updates": int(values.get("critic_update_count", -1)),
        "gae_audit_passed": actor_audit.get("passed") is True
        and _check_passed(actor_audit, "cross_trajectory_gae_numerical_parity"),
        "final_schedule_audit_passed": final_audit.get("passed") is True,
    }


def audit_pair(
    protocol: Mapping[str, Any],
    baseline_eval: Mapping[str, Any],
    baseline_summary: Mapping[str, Any],
    control_manifest: Mapping[str, Any],
    control_curve: Mapping[str, Any],
    control_diagnostics: Mapping[str, Any],
    control_actor_audit: Mapping[str, Any],
    control_final_audit: Mapping[str, Any],
    control_eval: Mapping[str, Any],
    control_summary: Mapping[str, Any],
    candidate_manifest: Mapping[str, Any],
    candidate_curve: Mapping[str, Any],
    candidate_diagnostics: Mapping[str, Any],
    candidate_actor_audit: Mapping[str, Any],
    candidate_final_audit: Mapping[str, Any],
    candidate_reward_audit: Mapping[str, Any],
    candidate_eval: Mapping[str, Any],
    candidate_summary: Mapping[str, Any],
    stream_comparison: Mapping[str, Any],
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def check(section: str, arm: str, name: str, passed: bool, observed: Any, required: Any) -> None:
        checks.append(
            {
                "section": section,
                "arm": arm,
                "name": name,
                "passed": bool(passed),
                "observed": observed,
                "required": required,
            }
        )

    comparable_fields = (
        "seed",
        "rollout_seed",
        "rollout_batch_size",
        "max_tokens_per_gpu",
        "actor_lr",
        "critic_lr",
        "kl_loss_coef",
        "kl_loss_type",
        "warmstart_run_dir",
        "warmstart_iteration",
        "source_commit",
        "source_tree_sha256",
        "prompt_data_sha256",
    )
    mismatches = {
        field: {
            "batch_gate": control_manifest.get(field),
            "fidelity_reward": candidate_manifest.get(field),
        }
        for field in comparable_fields
        if control_manifest.get(field) != candidate_manifest.get(field)
    }
    check("pair", "both", "matched_run_manifests", not mismatches, mismatches, {})

    expected_hash = protocol["dataset"]["ordered_plan_train_sha256"]
    observed_hashes = {
        "batch_gate": control_manifest.get("prompt_data_sha256"),
        "fidelity_reward": candidate_manifest.get("prompt_data_sha256"),
    }
    check(
        "pair",
        "both",
        "training_data_matches_preregistration",
        all(value == expected_hash for value in observed_hashes.values()),
        observed_hashes,
        {"exact": expected_hash},
    )
    expected_tokens = int(protocol["shared_training"]["max_tokens_per_gpu"])
    observed_tokens = {
        "batch_gate": control_manifest.get("max_tokens_per_gpu"),
        "fidelity_reward": candidate_manifest.get("max_tokens_per_gpu"),
    }
    check(
        "pair",
        "both",
        "packing_matches_preregistration",
        all(int(value) == expected_tokens for value in observed_tokens.values()),
        observed_tokens,
        {"exact": expected_tokens},
    )

    matching_pairs = [
        pair
        for pair in protocol["seed_pairs"]
        if int(pair["training_seed"]) == int(control_manifest.get("seed", -1))
        and int(pair["rollout_seed"]) == int(control_manifest.get("rollout_seed", -1))
    ]
    check(
        "pair",
        "both",
        "preregistered_seed_pair",
        len(matching_pairs) == 1,
        {
            "training_seed": control_manifest.get("seed"),
            "rollout_seed": control_manifest.get("rollout_seed"),
            "matching_orders": [pair.get("order") for pair in matching_pairs],
        },
        {"exactly_one_match_in_protocol": True},
    )

    expected_updates = int(protocol["shared_training"]["total_updates"])
    expected_tasks = expected_updates * int(protocol["shared_training"]["rollout_batch_size"])
    stream_observation = {
        "all_task_streams_match": stream_comparison.get("all_task_streams_match"),
        "updates": stream_comparison.get("updates"),
        "logical_tasks": stream_comparison.get("logical_tasks"),
    }
    check(
        "pair",
        "both",
        "matched_logical_task_streams",
        stream_comparison.get("all_task_streams_match") is True
        and int(stream_comparison.get("updates", -1)) == expected_updates
        and int(stream_comparison.get("logical_tasks", -1)) == expected_tasks,
        stream_observation,
        {
            "all_task_streams_match": True,
            "updates": expected_updates,
            "logical_tasks": expected_tasks,
        },
    )

    expected_arms = {arm["name"]: arm for arm in protocol["paired_arms"]}
    for name, manifest in (
        ("batch_gate", control_manifest),
        ("fidelity_reward", candidate_manifest),
    ):
        expected = expected_arms[name]
        observed = {
            "training_profile": manifest.get("training_profile"),
            "summary_reward_mode": manifest.get("summary_reward_mode"),
            "summary_reward_aggregation": manifest.get("summary_reward_aggregation"),
            "actor_requires_positive_reward": manifest.get("actor_requires_positive_reward"),
        }
        required = {
            "training_profile": expected["training_profile"],
            "summary_reward_mode": expected["summary_reward_mode"],
            "summary_reward_aggregation": expected["summary_reward_aggregation"],
            "actor_requires_positive_reward": True,
        }
        check("pair", name, "configured_reward_control", observed == required, observed, required)

    observations = {
        "batch_gate": _training_observations(
            protocol,
            control_curve,
            control_diagnostics,
            control_actor_audit,
            control_final_audit,
        ),
        "fidelity_reward": _training_observations(
            protocol,
            candidate_curve,
            candidate_diagnostics,
            candidate_actor_audit,
            candidate_final_audit,
        ),
    }
    gate = protocol["training_gate_per_arm"]
    for arm, observed in observations.items():
        for name, passed, required in (
            (
                "actor_phase_batches",
                observed["actor_phase_batches"] == int(protocol["shared_training"]["actor_phase_batches"]),
                {"exact": int(protocol["shared_training"]["actor_phase_batches"])},
            ),
            (
                "reward_bearing_actor_batches",
                observed["reward_bearing_actor_batches"] >= int(gate["minimum_reward_bearing_actor_batches"]),
                {"minimum": int(gate["minimum_reward_bearing_actor_batches"])},
            ),
            (
                "actor_optimizer_updates",
                observed["actor_optimizer_updates"] >= int(gate["minimum_actor_optimizer_updates"]),
                {"minimum": int(gate["minimum_actor_optimizer_updates"])},
            ),
            (
                "critic_optimizer_updates",
                observed["critic_optimizer_updates"] == int(gate["critic_optimizer_updates"]),
                {"exact": int(gate["critic_optimizer_updates"])},
            ),
            ("gae_audit_passed", observed["gae_audit_passed"], True),
            ("final_schedule_audit_passed", observed["final_schedule_audit_passed"], True),
        ):
            check("training", arm, name, passed, observed[name], required)

    minimum_compacted = int(
        protocol["candidate_training_gate"]["minimum_audited_compacted_logical_rollouts"]
    )
    check(
        "reward_audit",
        "fidelity_reward",
        "scalar_reward_reconstruction",
        candidate_reward_audit.get("passed") is True
        and int(candidate_reward_audit.get("compacted_logical_rollouts", 0)) >= minimum_compacted,
        {
            "passed": candidate_reward_audit.get("passed"),
            "compacted_logical_rollouts": candidate_reward_audit.get("compacted_logical_rollouts"),
            "summary_segments": candidate_reward_audit.get("summary_segments"),
            "errors": candidate_reward_audit.get("errors"),
        },
        {"passed": True, "minimum_compacted_logical_rollouts": minimum_compacted},
    )
    required_reward_mode = protocol["candidate_training_gate"].get(
        "required_reward_mode"
    )
    if required_reward_mode is not None:
        observed_modes = candidate_reward_audit.get("reward_modes")
        check(
            "reward_audit",
            "fidelity_reward",
            "reward_mode",
            observed_modes == [required_reward_mode],
            observed_modes,
            [required_reward_mode],
        )
    minimum_negative = protocol["candidate_training_gate"].get(
        "minimum_negative_shaped_rollouts"
    )
    if minimum_negative is not None:
        observed_negative = int(
            candidate_reward_audit.get("negative_shaped_rewards", -1)
        )
        check(
            "reward_audit",
            "fidelity_reward",
            "negative_failure_signal_observed",
            observed_negative >= int(minimum_negative),
            observed_negative,
            {"minimum": int(minimum_negative)},
        )
    required_range = protocol["candidate_training_gate"].get(
        "required_reward_range"
    )
    if required_range is not None:
        observed_range = [
            candidate_reward_audit.get("minimum_shaped_reward"),
            candidate_reward_audit.get("maximum_shaped_reward"),
        ]
        finite_range = all(isinstance(value, (int, float)) for value in observed_range)
        check(
            "reward_audit",
            "fidelity_reward",
            "shaped_reward_range",
            finite_range
            and float(observed_range[0]) >= float(required_range[0])
            and float(observed_range[1]) <= float(required_range[1]),
            observed_range,
            {"within": required_range},
        )

    candidate_gate = protocol["candidate_dev_gate_vs_sft"]
    candidate_deltas = {
        "exact_match_rate_delta": candidate_eval["exact_match_rate"] - baseline_eval["exact_match_rate"],
        "summary_micro_recall_delta": candidate_summary["micro_milestone_recall"]
        - baseline_summary["micro_milestone_recall"],
        "invented_plan_token_rate_delta": candidate_summary["invented_plan_token_rate"]
        - baseline_summary["invented_plan_token_rate"],
        "repeated_plan_token_rate_delta": candidate_summary["repeated_plan_token_rate"]
        - baseline_summary["repeated_plan_token_rate"],
    }
    for name, passed, required in (
        (
            "exact_match_rate_delta",
            candidate_deltas["exact_match_rate_delta"] >= candidate_gate["minimum_exact_match_rate_delta"],
            {"minimum": candidate_gate["minimum_exact_match_rate_delta"]},
        ),
        (
            "summary_micro_recall_delta",
            candidate_deltas["summary_micro_recall_delta"] >= candidate_gate["minimum_summary_micro_recall_delta"],
            {"minimum": candidate_gate["minimum_summary_micro_recall_delta"]},
        ),
        (
            "invented_plan_token_rate_delta",
            candidate_deltas["invented_plan_token_rate_delta"] <= candidate_gate["maximum_invented_plan_token_rate_increase"],
            {"maximum": candidate_gate["maximum_invented_plan_token_rate_increase"]},
        ),
        (
            "repeated_plan_token_rate_delta",
            candidate_deltas["repeated_plan_token_rate_delta"] <= candidate_gate["maximum_repeated_plan_token_rate_increase"],
            {"maximum": candidate_gate["maximum_repeated_plan_token_rate_increase"]},
        ),
        (
            "invalid_command_rate",
            candidate_eval["invalid_command_rate"] <= candidate_gate["maximum_invalid_command_rate"],
            {"maximum": candidate_gate["maximum_invalid_command_rate"]},
        ),
        (
            "truncated_rate",
            candidate_eval["truncated_rate"] <= candidate_gate["maximum_truncated_rate"],
            {"maximum": candidate_gate["maximum_truncated_rate"]},
        ),
        (
            "early_submit_rate",
            candidate_eval["early_submit_rate"] <= candidate_gate["maximum_early_submit_rate"],
            {"maximum": candidate_gate["maximum_early_submit_rate"]},
        ),
    ):
        observed = candidate_eval[name] if name in candidate_eval else candidate_deltas[name]
        check("candidate_dev_vs_sft", "fidelity_reward", name, passed, observed, required)

    paired_gate = protocol["paired_candidate_gate_vs_batch_gate"]
    paired = {
        "exact_match_rate_delta_fidelity_minus_batch": candidate_eval["exact_match_rate"]
        - control_eval["exact_match_rate"],
        "summary_micro_recall_delta_fidelity_minus_batch": candidate_summary["micro_milestone_recall"]
        - control_summary["micro_milestone_recall"],
        "invented_plan_token_rate_reduction": control_summary["invented_plan_token_rate"]
        - candidate_summary["invented_plan_token_rate"],
        "repeated_plan_token_rate_reduction": control_summary["repeated_plan_token_rate"]
        - candidate_summary["repeated_plan_token_rate"],
        "mean_summary_token_delta_fidelity_minus_batch": candidate_eval["mean_summary_tokens"]
        - control_eval["mean_summary_tokens"],
    }
    paired["best_invention_or_repetition_reduction"] = max(
        paired["invented_plan_token_rate_reduction"],
        paired["repeated_plan_token_rate_reduction"],
    )
    for name, passed, required in (
        (
            "exact_match_rate_delta_fidelity_minus_batch",
            paired["exact_match_rate_delta_fidelity_minus_batch"]
            >= -paired_gate["maximum_exact_match_rate_regression"],
            {"minimum": -paired_gate["maximum_exact_match_rate_regression"]},
        ),
        (
            "summary_micro_recall_delta_fidelity_minus_batch",
            paired["summary_micro_recall_delta_fidelity_minus_batch"]
            >= -paired_gate["maximum_summary_micro_recall_regression"],
            {"minimum": -paired_gate["maximum_summary_micro_recall_regression"]},
        ),
        (
            "best_invention_or_repetition_reduction",
            paired["best_invention_or_repetition_reduction"]
            >= paired_gate["minimum_invented_or_repeated_plan_token_rate_reduction"],
            {"minimum": paired_gate["minimum_invented_or_repeated_plan_token_rate_reduction"]},
        ),
        (
            "mean_summary_token_delta_fidelity_minus_batch",
            paired["mean_summary_token_delta_fidelity_minus_batch"]
            <= paired_gate["maximum_mean_summary_token_increase"],
            {"maximum": paired_gate["maximum_mean_summary_token_increase"]},
        ),
    ):
        check("paired_fidelity_vs_batch", "fidelity_reward", name, passed, paired[name], required)

    failed = [
        f"{item['section']}:{item['arm']}:{item['name']}"
        for item in checks
        if not item["passed"]
    ]
    return {
        "schema_version": 1,
        "protocol_name": protocol["name"],
        "passed": not failed,
        "failed_checks": failed,
        "checks": checks,
        "training_observations": observations,
        "candidate_dev_metrics_vs_sft": candidate_deltas,
        "paired_metrics": paired,
        "reward_audit": dict(candidate_reward_audit),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in (
        "protocol",
        "baseline-eval",
        "baseline-summary",
        "control-manifest",
        "control-curve",
        "control-diagnostics",
        "control-actor-audit",
        "control-final-audit",
        "control-eval",
        "control-summary",
        "candidate-manifest",
        "candidate-curve",
        "candidate-diagnostics",
        "candidate-actor-audit",
        "candidate-final-audit",
        "candidate-reward-audit",
        "candidate-eval",
        "candidate-summary",
        "stream-comparison",
        "output",
    ):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    values = vars(args)

    def load(name: str) -> dict[str, Any]:
        return json.loads(Path(values[name]).read_text(encoding="utf-8"))

    payload = audit_pair(
        load("protocol"),
        load("baseline_eval"),
        load("baseline_summary"),
        load("control_manifest"),
        load("control_curve"),
        load("control_diagnostics"),
        load("control_actor_audit"),
        load("control_final_audit"),
        load("control_eval"),
        load("control_summary"),
        load("candidate_manifest"),
        load("candidate_curve"),
        load("candidate_diagnostics"),
        load("candidate_actor_audit"),
        load("candidate_final_audit"),
        load("candidate_reward_audit"),
        load("candidate_eval"),
        load("candidate_summary"),
        load("stream_comparison"),
    )
    output = Path(values["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
