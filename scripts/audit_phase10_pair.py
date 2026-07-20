#!/usr/bin/env python3
"""Audit one preregistered phase-10 actor-admission threshold pair."""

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


def audit_pair(
    protocol: Mapping[str, Any],
    baseline_eval: Mapping[str, Any],
    baseline_summary: Mapping[str, Any],
    any_manifest: Mapping[str, Any],
    any_curve: Mapping[str, Any],
    any_diagnostics: Mapping[str, Any],
    any_actor_audit: Mapping[str, Any],
    any_final_audit: Mapping[str, Any],
    any_reward_audit: Mapping[str, Any],
    any_eval: Mapping[str, Any],
    any_summary: Mapping[str, Any],
    perfect_manifest: Mapping[str, Any],
    perfect_curve: Mapping[str, Any],
    perfect_diagnostics: Mapping[str, Any],
    perfect_actor_audit: Mapping[str, Any],
    perfect_final_audit: Mapping[str, Any],
    perfect_reward_audit: Mapping[str, Any],
    perfect_eval: Mapping[str, Any],
    perfect_summary: Mapping[str, Any],
    stream_comparison: Mapping[str, Any],
    threshold_intervention_audit: Mapping[str, Any],
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def check(
        section: str,
        arm: str,
        name: str,
        passed: bool,
        observed: Any,
        required: Any,
    ) -> None:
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

    manifests = {"any_success": any_manifest, "perfect_fidelity": perfect_manifest}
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
        field: {arm: manifest.get(field) for arm, manifest in manifests.items()}
        for field in comparable_fields
        if any_manifest.get(field) != perfect_manifest.get(field)
    }
    check("pair", "both", "matched_run_manifests", not mismatches, mismatches, {})

    expected_sha = protocol["dataset"]["ordered_plan_train_sha256"]
    observed_sha = {
        arm: manifest.get("prompt_data_sha256")
        for arm, manifest in manifests.items()
    }
    check(
        "pair",
        "both",
        "training_data_matches_preregistration",
        all(value == expected_sha for value in observed_sha.values()),
        observed_sha,
        {"exact": expected_sha},
    )

    seed_matches = [
        pair
        for pair in protocol["seed_pairs"]
        if int(pair["training_seed"]) == int(any_manifest.get("seed", -1))
        and int(pair["rollout_seed"]) == int(any_manifest.get("rollout_seed", -1))
    ]
    check(
        "pair",
        "both",
        "preregistered_seed_pair",
        len(seed_matches) == 1,
        {
            "training_seed": any_manifest.get("seed"),
            "rollout_seed": any_manifest.get("rollout_seed"),
            "matching_orders": [item.get("order") for item in seed_matches],
        },
        {"exactly_one_match_in_protocol": True},
    )

    expected_updates = int(protocol["shared_training"]["total_updates"])
    expected_tasks = expected_updates * int(
        protocol["shared_training"]["rollout_batch_size"]
    )
    stream = {
        "all_task_streams_match": stream_comparison.get("all_task_streams_match"),
        "updates": stream_comparison.get("updates"),
        "logical_tasks": stream_comparison.get("logical_tasks"),
    }
    check(
        "pair",
        "both",
        "matched_logical_task_streams",
        stream["all_task_streams_match"] is True
        and int(stream["updates"] or -1) == expected_updates
        and int(stream["logical_tasks"] or -1) == expected_tasks,
        stream,
        {
            "all_task_streams_match": True,
            "updates": expected_updates,
            "logical_tasks": expected_tasks,
        },
    )

    expected_arms = {arm["name"]: arm for arm in protocol["paired_arms"]}
    for arm, manifest in manifests.items():
        expected = expected_arms[arm]
        observed = {
            "training_profile": manifest.get("training_profile"),
            "actor_positive_reward_advantages_only": manifest.get(
                "actor_positive_reward_advantages_only"
            ),
            "actor_reward_threshold": manifest.get("actor_reward_threshold"),
            "actor_requires_positive_reward": manifest.get(
                "actor_requires_positive_reward"
            ),
            "summary_reward_mode": manifest.get("summary_reward_mode"),
            "summary_reward_aggregation": manifest.get(
                "summary_reward_aggregation"
            ),
            "kl_loss_coef": manifest.get("kl_loss_coef"),
        }
        required = {
            "training_profile": expected["training_profile"],
            "actor_positive_reward_advantages_only": True,
            "actor_reward_threshold": expected["actor_reward_threshold"],
            "actor_requires_positive_reward": True,
            "summary_reward_mode": protocol["reward_definition"][
                "summary_reward_mode"
            ],
            "summary_reward_aggregation": protocol["reward_definition"][
                "summary_reward_aggregation"
            ],
            "kl_loss_coef": 0.0,
        }
        check(
            "pair", arm, "configured_actor_threshold", observed == required, observed, required
        )

    curves = {"any_success": any_curve, "perfect_fidelity": perfect_curve}
    diagnostics = {
        "any_success": any_diagnostics,
        "perfect_fidelity": perfect_diagnostics,
    }
    actor_audits = {
        "any_success": any_actor_audit,
        "perfect_fidelity": perfect_actor_audit,
    }
    final_audits = {
        "any_success": any_final_audit,
        "perfect_fidelity": perfect_final_audit,
    }
    reward_audits = {
        "any_success": any_reward_audit,
        "perfect_fidelity": perfect_reward_audit,
    }
    actor_start = int(protocol["shared_training"]["critic_only_updates"])
    gate = protocol["training_gate_per_arm"]
    training_observations: dict[str, dict[str, Any]] = {}
    for arm in manifests:
        actor_rows = [
            row
            for row in curves[arm].get("curve", [])
            if int(row.get("update", -1)) >= actor_start
        ]
        run = diagnostics[arm].get("arms", {}).get("run", {})
        reward = reward_audits[arm]
        observed = {
            "actor_phase_batches": len(actor_rows),
            "actor_eligible_batches": sum(
                int(row.get("actor_eligible_logical_rollouts", 0)) > 0
                for row in actor_rows
            ),
            "actor_optimizer_updates": int(run.get("actor_update_count", -1)),
            "critic_optimizer_updates": int(run.get("critic_update_count", -1)),
            "actor_audit_passed": actor_audits[arm].get("passed") is True
            and _check_passed(
                actor_audits[arm], "cross_trajectory_gae_numerical_parity"
            )
            and _check_passed(
                actor_audits[arm],
                "below_threshold_actor_advantages_masked_after_gae",
            ),
            "final_audit_passed": final_audits[arm].get("passed") is True,
            "reward_audit_passed": reward.get("passed") is True
            and not reward.get("errors"),
            "compacted_logical_rollouts": int(
                reward.get("compacted_logical_rollouts", -1)
            ),
            "negative_shaped_rewards": int(
                reward.get("negative_shaped_rewards", -1)
            ),
            "reward_range": [
                reward.get("minimum_shaped_reward"),
                reward.get("maximum_shaped_reward"),
            ],
        }
        training_observations[arm] = observed
        requirements = (
            (
                "actor_phase_batches",
                observed["actor_phase_batches"]
                == int(protocol["shared_training"]["actor_phase_batches"]),
                {"exact": protocol["shared_training"]["actor_phase_batches"]},
            ),
            (
                "actor_eligible_batches",
                observed["actor_eligible_batches"]
                >= int(gate["minimum_actor_eligible_batches"]),
                {"minimum": gate["minimum_actor_eligible_batches"]},
            ),
            (
                "actor_optimizer_updates",
                observed["actor_optimizer_updates"]
                >= int(gate["minimum_actor_optimizer_updates"]),
                {"minimum": gate["minimum_actor_optimizer_updates"]},
            ),
            (
                "critic_optimizer_updates",
                observed["critic_optimizer_updates"]
                == int(gate["critic_optimizer_updates"]),
                {"exact": gate["critic_optimizer_updates"]},
            ),
            ("actor_audit_passed", observed["actor_audit_passed"], True),
            ("final_audit_passed", observed["final_audit_passed"], True),
            ("reward_audit_passed", observed["reward_audit_passed"], True),
            (
                "audited_compacted_logical_rollouts",
                observed["compacted_logical_rollouts"]
                >= int(gate["minimum_audited_compacted_logical_rollouts"]),
                {"minimum": gate["minimum_audited_compacted_logical_rollouts"]},
            ),
            (
                "negative_shaped_rewards",
                observed["negative_shaped_rewards"]
                >= int(gate["minimum_negative_shaped_rollouts"]),
                {"minimum": gate["minimum_negative_shaped_rollouts"]},
            ),
            (
                "shaped_reward_range",
                observed["reward_range"][0] is not None
                and observed["reward_range"][1] is not None
                and float(observed["reward_range"][0])
                >= float(gate["required_reward_range"][0])
                and float(observed["reward_range"][1])
                <= float(gate["required_reward_range"][1]),
                {"within": gate["required_reward_range"]},
            ),
        )
        requirement_observations = {
            "audited_compacted_logical_rollouts": observed[
                "compacted_logical_rollouts"
            ],
            "shaped_reward_range": observed["reward_range"],
        }
        for name, passed, required in requirements:
            check(
                "training",
                arm,
                name,
                passed,
                requirement_observations.get(name, observed.get(name)),
                required,
            )

    successful_distribution = perfect_reward_audit.get(
        "summary_fidelity_multiplier_distribution", {}
    ).get("successful", {})
    perfect_successes = int(
        successful_distribution.get("counts_at_or_above", {}).get("1.00", -1)
    )
    minimum_perfect = int(
        protocol["candidate_training_gate"][
            "minimum_perfect_fidelity_successful_training_trajectories"
        ]
    )
    check(
        "training",
        "perfect_fidelity",
        "perfect_fidelity_successful_training_trajectories",
        perfect_successes >= minimum_perfect,
        perfect_successes,
        {"minimum": minimum_perfect},
    )

    required_intervention = {
        "rollout_trajectories_identical_before_intervention",
        "train_sample_keys_identical",
        "raw_rewards_identical",
        "shaped_rewards_identical",
        "value_predictions_identical_before_actor_routing",
        "returns_identical_after_actor_routing",
        "actor_loss_masks_identical",
        "above_threshold_actor_advantages_unchanged",
        "candidate_at_or_below_threshold_actor_advantages_zero",
        "control_only_threshold_actor_signal_present",
        "candidate_below_threshold_critic_targets_preserved",
    }
    passed_intervention = {
        item.get("name")
        for item in threshold_intervention_audit.get("checks", [])
        if item.get("passed") is True
    }
    missing_intervention = sorted(required_intervention - passed_intervention)
    check(
        "actor_threshold",
        "perfect_fidelity",
        "cross_arm_actor_only_threshold_intervention",
        threshold_intervention_audit.get("passed") is True
        and not missing_intervention,
        {
            "artifact_passed": threshold_intervention_audit.get("passed"),
            "missing_or_failed_checks": missing_intervention,
            "summary": threshold_intervention_audit.get("summary"),
        },
        {"passed": True, "required_checks": sorted(required_intervention)},
    )

    dev_gate = protocol["candidate_dev_gate_vs_sft"]
    candidate_metrics = {
        "exact_match_rate_delta": float(perfect_eval["exact_match_rate"])
        - float(baseline_eval["exact_match_rate"]),
        "summary_micro_recall_delta": float(
            perfect_summary["micro_milestone_recall"]
        )
        - float(baseline_summary["micro_milestone_recall"]),
        "invented_plan_token_rate_delta": float(
            perfect_summary["invented_plan_token_rate"]
        )
        - float(baseline_summary["invented_plan_token_rate"]),
        "repeated_plan_token_rate_delta": float(
            perfect_summary["repeated_plan_token_rate"]
        )
        - float(baseline_summary["repeated_plan_token_rate"]),
        "mean_summary_tokens": float(perfect_eval["mean_summary_tokens"]),
        "mean_summary_token_increase": float(perfect_eval["mean_summary_tokens"])
        - float(baseline_eval["mean_summary_tokens"]),
    }
    for name, threshold_key, kind in (
        ("exact_match_rate_delta", "minimum_exact_match_rate_delta", "minimum"),
        (
            "summary_micro_recall_delta",
            "minimum_summary_micro_recall_delta",
            "minimum",
        ),
        (
            "invented_plan_token_rate_delta",
            "maximum_invented_plan_token_rate_increase",
            "maximum",
        ),
        (
            "repeated_plan_token_rate_delta",
            "maximum_repeated_plan_token_rate_increase",
            "maximum",
        ),
        ("mean_summary_tokens", "minimum_mean_summary_tokens", "minimum"),
        (
            "mean_summary_token_increase",
            "maximum_mean_summary_token_increase",
            "maximum",
        ),
    ):
        threshold = float(dev_gate[threshold_key])
        value = candidate_metrics[name]
        passed = value >= threshold if kind == "minimum" else value <= threshold
        check(
            "candidate_dev_vs_sft",
            "perfect_fidelity",
            name,
            passed,
            value,
            {kind: threshold},
        )
    for metric in ("invalid_command_rate", "truncated_rate", "early_submit_rate"):
        maximum = float(dev_gate[f"maximum_{metric}"])
        value = float(perfect_eval[metric])
        check(
            "candidate_dev_vs_sft",
            "perfect_fidelity",
            metric,
            value <= maximum,
            value,
            {"maximum": maximum},
        )

    pair_gate = protocol["paired_candidate_gate_vs_any_success"]
    paired_metrics = {
        "exact_match_rate_regression": float(any_eval["exact_match_rate"])
        - float(perfect_eval["exact_match_rate"]),
        "summary_micro_recall_regression": float(
            any_summary["micro_milestone_recall"]
        )
        - float(perfect_summary["micro_milestone_recall"]),
        "invented_plan_token_rate_regression": float(
            perfect_summary["invented_plan_token_rate"]
        )
        - float(any_summary["invented_plan_token_rate"]),
        "repeated_plan_token_rate_reduction": float(
            any_summary["repeated_plan_token_rate"]
        )
        - float(perfect_summary["repeated_plan_token_rate"]),
    }
    for name, key, kind in (
        (
            "exact_match_rate_regression",
            "maximum_exact_match_rate_regression",
            "maximum",
        ),
        (
            "summary_micro_recall_regression",
            "maximum_summary_micro_recall_regression",
            "maximum",
        ),
        (
            "invented_plan_token_rate_regression",
            "maximum_invented_plan_token_rate_regression",
            "maximum",
        ),
        (
            "repeated_plan_token_rate_reduction",
            "minimum_repeated_plan_token_rate_reduction",
            "minimum",
        ),
    ):
        threshold = float(pair_gate[key])
        value = paired_metrics[name]
        passed = value <= threshold if kind == "maximum" else value >= threshold
        check(
            "paired_candidate_vs_any_success",
            "perfect_fidelity",
            name,
            passed,
            value,
            {kind: threshold},
        )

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
        "training_observations": training_observations,
        "perfect_fidelity_successful_training_trajectories": perfect_successes,
        "candidate_dev_metrics_vs_sft": candidate_metrics,
        "paired_metrics": paired_metrics,
        "threshold_intervention_audit_summary": threshold_intervention_audit.get(
            "summary"
        ),
    }


def _load(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--baseline-eval", required=True)
    parser.add_argument("--baseline-summary", required=True)
    for arm in ("any", "perfect"):
        parser.add_argument(f"--{arm}-manifest", required=True)
        parser.add_argument(f"--{arm}-curve", required=True)
        parser.add_argument(f"--{arm}-diagnostics", required=True)
        parser.add_argument(f"--{arm}-actor-audit", required=True)
        parser.add_argument(f"--{arm}-final-audit", required=True)
        parser.add_argument(f"--{arm}-reward-audit", required=True)
        parser.add_argument(f"--{arm}-eval", required=True)
        parser.add_argument(f"--{arm}-summary", required=True)
    parser.add_argument("--stream-comparison", required=True)
    parser.add_argument("--threshold-intervention-audit", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = audit_pair(
        _load(args.protocol),
        _load(args.baseline_eval),
        _load(args.baseline_summary),
        _load(args.any_manifest),
        _load(args.any_curve),
        _load(args.any_diagnostics),
        _load(args.any_actor_audit),
        _load(args.any_final_audit),
        _load(args.any_reward_audit),
        _load(args.any_eval),
        _load(args.any_summary),
        _load(args.perfect_manifest),
        _load(args.perfect_curve),
        _load(args.perfect_diagnostics),
        _load(args.perfect_actor_audit),
        _load(args.perfect_final_audit),
        _load(args.perfect_reward_audit),
        _load(args.perfect_eval),
        _load(args.perfect_summary),
        _load(args.stream_comparison),
        _load(args.threshold_intervention_audit),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
