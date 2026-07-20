#!/usr/bin/env python3
"""Audit one preregistered phase-9 dense actor-routing pair."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
from typing import Any, Mapping

try:
    from scripts.audit_phase5_pair import audit_pair as audit_actor_pair
except ModuleNotFoundError:  # Support `python scripts/audit_phase9_pair.py`.
    from audit_phase5_pair import audit_pair as audit_actor_pair


def _check_passed(audit: Mapping[str, Any], name: str) -> bool:
    return any(
        item.get("name") == name and item.get("passed") is True
        for item in audit.get("checks", [])
    )


def _compatibility_protocol(protocol: Mapping[str, Any]) -> dict[str, Any]:
    """Let the phase-5 auditor supply pair/training invariants only."""
    compatible = deepcopy(dict(protocol))
    compatible["dev_gate_per_arm_vs_sft"] = {
        "tasks": 60,
        "task_type": "ordered_plan",
        "minimum_exact_match_rate_delta": -1.0,
        "minimum_summary_micro_recall_delta": -1.0,
        "maximum_invented_plan_token_rate_increase": 1.0,
        "maximum_repeated_plan_token_rate_increase": 1.0,
        "maximum_invalid_command_rate": 1.0,
        "maximum_truncated_rate": 1.0,
        "maximum_early_submit_rate": 1.0,
    }
    compatible["paired_positive_gate_vs_batch_gate"] = {
        "maximum_exact_match_rate_regression": 1.0,
        "maximum_summary_micro_recall_regression": 1.0,
        "maximum_invented_plan_token_rate_regression": 1.0,
        "maximum_repeated_plan_token_rate_regression": 1.0,
        "maximum_mean_summary_token_increase": 1e9,
        "minimum_best_exact_or_recall_improvement": -1.0,
    }
    return compatible


def audit_pair(
    protocol: Mapping[str, Any],
    baseline_eval: Mapping[str, Any],
    baseline_summary: Mapping[str, Any],
    batch_manifest: Mapping[str, Any],
    batch_curve: Mapping[str, Any],
    batch_diagnostics: Mapping[str, Any],
    batch_actor_audit: Mapping[str, Any],
    batch_final_audit: Mapping[str, Any],
    batch_reward_audit: Mapping[str, Any],
    batch_eval: Mapping[str, Any],
    batch_summary: Mapping[str, Any],
    positive_manifest: Mapping[str, Any],
    positive_curve: Mapping[str, Any],
    positive_diagnostics: Mapping[str, Any],
    positive_actor_audit: Mapping[str, Any],
    positive_final_audit: Mapping[str, Any],
    positive_reward_audit: Mapping[str, Any],
    positive_eval: Mapping[str, Any],
    positive_summary: Mapping[str, Any],
    stream_comparison: Mapping[str, Any],
    routing_intervention_audit: Mapping[str, Any],
) -> dict[str, Any]:
    base = audit_actor_pair(
        _compatibility_protocol(protocol),
        baseline_eval,
        baseline_summary,
        batch_manifest,
        batch_curve,
        batch_diagnostics,
        batch_actor_audit,
        batch_final_audit,
        batch_eval,
        batch_summary,
        positive_manifest,
        positive_curve,
        positive_diagnostics,
        positive_actor_audit,
        positive_final_audit,
        positive_eval,
        positive_summary,
        stream_comparison,
    )
    checks = [
        item
        for item in base["checks"]
        if item["section"] not in {"dev_vs_sft", "paired_positive_vs_batch"}
    ]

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

    expected_arms = {arm["name"]: arm for arm in protocol["paired_arms"]}
    for arm, manifest in (
        ("batch_gate", batch_manifest),
        ("positive_advantages", positive_manifest),
    ):
        expected = expected_arms[arm]
        observed = {
            "summary_reward_mode": manifest.get("summary_reward_mode"),
            "summary_reward_aggregation": manifest.get(
                "summary_reward_aggregation"
            ),
        }
        required = {
            "summary_reward_mode": expected["summary_reward_mode"],
            "summary_reward_aggregation": expected[
                "summary_reward_aggregation"
            ],
        }
        check(
            "pair",
            arm,
            "configured_dense_reward",
            observed == required,
            observed,
            required,
        )

    reward_gate = protocol["training_gate_per_arm"]
    reward_summaries: dict[str, dict[str, Any]] = {}
    for arm, reward_audit in (
        ("batch_gate", batch_reward_audit),
        ("positive_advantages", positive_reward_audit),
    ):
        summary = {
            "passed": reward_audit.get("passed"),
            "compacted_logical_rollouts": int(
                reward_audit.get("compacted_logical_rollouts", -1)
            ),
            "reward_modes": reward_audit.get("reward_modes"),
            "negative_shaped_rewards": int(
                reward_audit.get("negative_shaped_rewards", -1)
            ),
            "minimum_shaped_reward": reward_audit.get(
                "minimum_shaped_reward"
            ),
            "maximum_shaped_reward": reward_audit.get(
                "maximum_shaped_reward"
            ),
            "errors": reward_audit.get("errors"),
        }
        reward_summaries[arm] = summary
        minimum_rollouts = int(
            reward_gate["minimum_audited_compacted_logical_rollouts"]
        )
        check(
            "reward_audit",
            arm,
            "scalar_reward_reconstruction",
            summary["passed"] is True
            and not summary["errors"]
            and summary["compacted_logical_rollouts"] >= minimum_rollouts,
            {
                "passed": summary["passed"],
                "errors": summary["errors"],
                "compacted_logical_rollouts": summary[
                    "compacted_logical_rollouts"
                ],
            },
            {"passed": True, "minimum_compacted_logical_rollouts": minimum_rollouts},
        )
        required_mode = protocol["reward_definition"]["summary_reward_mode"]
        check(
            "reward_audit",
            arm,
            "reward_mode",
            summary["reward_modes"] == [required_mode],
            summary["reward_modes"],
            [required_mode],
        )
        minimum_negative = int(reward_gate["minimum_negative_shaped_rollouts"])
        check(
            "reward_audit",
            arm,
            "negative_failure_signal_observed",
            summary["negative_shaped_rewards"] >= minimum_negative,
            summary["negative_shaped_rewards"],
            {"minimum": minimum_negative},
        )
        required_range = reward_gate["required_reward_range"]
        observed_range = [
            summary["minimum_shaped_reward"],
            summary["maximum_shaped_reward"],
        ]
        in_range = (
            all(value is not None for value in observed_range)
            and float(observed_range[0]) >= float(required_range[0])
            and float(observed_range[1]) <= float(required_range[1])
        )
        check(
            "reward_audit",
            arm,
            "shaped_reward_range",
            in_range,
            observed_range,
            {"within": required_range},
        )

    routing_checks = {
        "raw_reward_aligned_with_saved_logical_trajectory": _check_passed(
            positive_actor_audit,
            "raw_reward_aligned_with_saved_logical_trajectory",
        ),
        "nonpositive_actor_advantages_masked_after_gae": _check_passed(
            positive_actor_audit,
            "nonpositive_reward_actor_advantages_masked_after_gae",
        ),
        "returns_unchanged_by_actor_mask": _check_passed(
            positive_actor_audit,
            "cross_trajectory_gae_numerical_parity",
        ),
        "critic_uses_all_trajectories": (
            int(
                base["training_observations"]["positive_advantages"][
                    "critic_optimizer_updates"
                ]
            )
            == int(reward_gate["critic_optimizer_updates"])
            and reward_summaries["positive_advantages"][
                "compacted_logical_rollouts"
            ]
            >= int(reward_gate["minimum_audited_compacted_logical_rollouts"])
        ),
    }
    for name, passed in routing_checks.items():
        check("actor_routing", "positive_advantages", name, passed, passed, True)

    required_intervention_checks = {
        "rollout_trajectories_identical_before_intervention",
        "train_sample_keys_identical",
        "raw_rewards_identical",
        "shaped_rewards_identical",
        "value_predictions_identical_before_actor_routing",
        "returns_identical_after_actor_routing",
        "actor_loss_masks_identical",
        "mixed_positive_and_nonpositive_logical_rollouts_present",
        "positive_actor_advantages_unchanged",
        "candidate_nonpositive_actor_advantages_zero",
        "control_nonpositive_actor_signal_present",
        "candidate_nonpositive_critic_targets_preserved",
    }
    passed_intervention_checks = {
        item.get("name")
        for item in routing_intervention_audit.get("checks", [])
        if item.get("passed") is True
    }
    missing_intervention_checks = sorted(
        required_intervention_checks - passed_intervention_checks
    )
    check(
        "actor_routing",
        "positive_advantages",
        "cross_arm_actor_only_tensor_intervention",
        routing_intervention_audit.get("passed") is True
        and not missing_intervention_checks,
        {
            "artifact_passed": routing_intervention_audit.get("passed"),
            "missing_or_failed_checks": missing_intervention_checks,
            "summary": routing_intervention_audit.get("summary"),
        },
        {"passed": True, "required_checks": sorted(required_intervention_checks)},
    )

    dev_gate = protocol["candidate_dev_gate_vs_sft"]
    candidate_metrics = {
        "exact_match_rate_delta": float(positive_eval["exact_match_rate"])
        - float(baseline_eval["exact_match_rate"]),
        "summary_micro_recall_delta": float(
            positive_summary["micro_milestone_recall"]
        )
        - float(baseline_summary["micro_milestone_recall"]),
        "invented_plan_token_rate_delta": float(
            positive_summary["invented_plan_token_rate"]
        )
        - float(baseline_summary["invented_plan_token_rate"]),
        "repeated_plan_token_rate_delta": float(
            positive_summary["repeated_plan_token_rate"]
        )
        - float(baseline_summary["repeated_plan_token_rate"]),
        "mean_summary_tokens": float(positive_eval["mean_summary_tokens"]),
        "mean_summary_token_increase": float(
            positive_eval["mean_summary_tokens"]
        )
        - float(baseline_eval["mean_summary_tokens"]),
    }
    for name, threshold_key, comparison in (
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
        passed = value >= threshold if comparison == "minimum" else value <= threshold
        check(
            "candidate_dev_vs_sft",
            "positive_advantages",
            name,
            passed,
            value,
            {comparison: threshold},
        )
    for metric in ("invalid_command_rate", "truncated_rate", "early_submit_rate"):
        maximum = float(dev_gate[f"maximum_{metric}"])
        value = float(positive_eval[metric])
        check(
            "candidate_dev_vs_sft",
            "positive_advantages",
            metric,
            value <= maximum,
            value,
            {"maximum": maximum},
        )

    pair_gate = protocol["paired_candidate_gate_vs_signed_control"]
    paired_metrics = {
        "exact_match_rate_improvement": float(positive_eval["exact_match_rate"])
        - float(batch_eval["exact_match_rate"]),
        "summary_micro_recall_improvement": float(
            positive_summary["micro_milestone_recall"]
        )
        - float(batch_summary["micro_milestone_recall"]),
        "mean_summary_token_improvement": float(
            positive_eval["mean_summary_tokens"]
        )
        - float(batch_eval["mean_summary_tokens"]),
    }
    for name, threshold_key in (
        ("exact_match_rate_improvement", "minimum_exact_match_rate_improvement"),
        (
            "summary_micro_recall_improvement",
            "minimum_summary_micro_recall_improvement",
        ),
        (
            "mean_summary_token_improvement",
            "minimum_mean_summary_token_improvement",
        ),
    ):
        threshold = float(pair_gate[threshold_key])
        value = paired_metrics[name]
        check(
            "paired_candidate_vs_signed_control",
            "positive_advantages",
            name,
            value >= threshold,
            value,
            {"minimum": threshold},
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
        "training_observations": base["training_observations"],
        "reward_audits": reward_summaries,
        "routing_intervention_audit_summary": routing_intervention_audit.get(
            "summary"
        ),
        "candidate_dev_metrics_vs_sft": candidate_metrics,
        "paired_metrics": paired_metrics,
    }


def _load(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--baseline-eval", required=True)
    parser.add_argument("--baseline-summary", required=True)
    for arm in ("batch", "positive"):
        parser.add_argument(f"--{arm}-manifest", required=True)
        parser.add_argument(f"--{arm}-curve", required=True)
        parser.add_argument(f"--{arm}-diagnostics", required=True)
        parser.add_argument(f"--{arm}-actor-audit", required=True)
        parser.add_argument(f"--{arm}-final-audit", required=True)
        parser.add_argument(f"--{arm}-reward-audit", required=True)
        parser.add_argument(f"--{arm}-eval", required=True)
        parser.add_argument(f"--{arm}-summary", required=True)
    parser.add_argument("--stream-comparison", required=True)
    parser.add_argument("--routing-intervention-audit", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = audit_pair(
        _load(args.protocol),
        _load(args.baseline_eval),
        _load(args.baseline_summary),
        _load(args.batch_manifest),
        _load(args.batch_curve),
        _load(args.batch_diagnostics),
        _load(args.batch_actor_audit),
        _load(args.batch_final_audit),
        _load(args.batch_reward_audit),
        _load(args.batch_eval),
        _load(args.batch_summary),
        _load(args.positive_manifest),
        _load(args.positive_curve),
        _load(args.positive_diagnostics),
        _load(args.positive_actor_audit),
        _load(args.positive_final_audit),
        _load(args.positive_reward_audit),
        _load(args.positive_eval),
        _load(args.positive_summary),
        _load(args.stream_comparison),
        _load(args.routing_intervention_audit),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
