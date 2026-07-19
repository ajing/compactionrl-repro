#!/usr/bin/env python3
"""Audit one preregistered phase-5 batch-gate/positive-advantage pair."""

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
        row
        for row in curve.get("curve", [])
        if int(row.get("update", -1)) >= actor_start
    ]
    values = diagnostics.get("arms", {}).get("run", {})
    return {
        "actor_phase_batches": len(actor_rows),
        "reward_bearing_actor_batches": sum(
            int(row.get("positive_logical_rollouts", 0)) > 0
            for row in actor_rows
        ),
        "actor_optimizer_updates": int(values.get("actor_update_count", -1)),
        "critic_optimizer_updates": int(values.get("critic_update_count", -1)),
        "gae_audit_passed": actor_audit.get("passed") is True
        and _check_passed(actor_audit, "cross_trajectory_gae_numerical_parity"),
        "final_schedule_audit_passed": final_audit.get("passed") is True,
        "zero_reward_actor_advantages_masked": _check_passed(
            actor_audit,
            "zero_reward_actor_advantages_masked_after_gae",
        ),
    }


def audit_pair(
    protocol: Mapping[str, Any],
    baseline_eval: Mapping[str, Any],
    baseline_summary: Mapping[str, Any],
    batch_manifest: Mapping[str, Any],
    batch_curve: Mapping[str, Any],
    batch_diagnostics: Mapping[str, Any],
    batch_actor_audit: Mapping[str, Any],
    batch_final_audit: Mapping[str, Any],
    batch_eval: Mapping[str, Any],
    batch_summary: Mapping[str, Any],
    positive_manifest: Mapping[str, Any],
    positive_curve: Mapping[str, Any],
    positive_diagnostics: Mapping[str, Any],
    positive_actor_audit: Mapping[str, Any],
    positive_final_audit: Mapping[str, Any],
    positive_eval: Mapping[str, Any],
    positive_summary: Mapping[str, Any],
    stream_comparison: Mapping[str, Any],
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
            "batch_gate": batch_manifest.get(field),
            "positive_advantages": positive_manifest.get(field),
        }
        for field in comparable_fields
        if batch_manifest.get(field) != positive_manifest.get(field)
    }
    check("pair", "both", "matched_run_manifests", not mismatches, mismatches, {})
    if protocol.get("dataset", {}).get("require_run_manifest_sha256"):
        expected_data_sha256 = protocol["dataset"][
            "ordered_plan_train_sha256"
        ]
        observed_data_sha256 = {
            "batch_gate": batch_manifest.get("prompt_data_sha256"),
            "positive_advantages": positive_manifest.get(
                "prompt_data_sha256"
            ),
        }
        check(
            "pair",
            "both",
            "training_data_matches_preregistration",
            all(
                value == expected_data_sha256
                for value in observed_data_sha256.values()
            ),
            observed_data_sha256,
            {"exact": expected_data_sha256},
        )
    if "max_tokens_per_gpu" in protocol["shared_training"]:
        expected_max_tokens = int(
            protocol["shared_training"]["max_tokens_per_gpu"]
        )
        observed_max_tokens = {
            "batch_gate": batch_manifest.get("max_tokens_per_gpu"),
            "positive_advantages": positive_manifest.get(
                "max_tokens_per_gpu"
            ),
        }
        check(
            "pair",
            "both",
            "packing_matches_preregistration",
            all(
                int(value) == expected_max_tokens
                for value in observed_max_tokens.values()
                if value is not None
            )
            and all(value is not None for value in observed_max_tokens.values()),
            observed_max_tokens,
            {"exact": expected_max_tokens},
        )

    matching_seed_pairs = [
        pair
        for pair in protocol["seed_pairs"]
        if int(pair["training_seed"]) == int(batch_manifest.get("seed", -1))
        and int(pair["rollout_seed"])
        == int(batch_manifest.get("rollout_seed", -1))
    ]
    check(
        "pair",
        "both",
        "preregistered_seed_pair",
        len(matching_seed_pairs) == 1,
        {
            "training_seed": batch_manifest.get("seed"),
            "rollout_seed": batch_manifest.get("rollout_seed"),
            "matching_orders": [pair.get("order") for pair in matching_seed_pairs],
        },
        {"exactly_one_match_in_protocol": True},
    )

    expected_updates = int(protocol["shared_training"]["total_updates"])
    expected_tasks = expected_updates * int(
        protocol["shared_training"]["rollout_batch_size"]
    )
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

    expected_profiles = {
        arm["name"]: arm for arm in protocol["paired_arms"]
    }
    for name, manifest in (
        ("batch_gate", batch_manifest),
        ("positive_advantages", positive_manifest),
    ):
        expected = expected_profiles[name]
        observed = {
            "training_profile": manifest.get("training_profile"),
            "actor_positive_reward_advantages_only": manifest.get(
                "actor_positive_reward_advantages_only"
            ),
            "actor_requires_positive_reward": manifest.get(
                "actor_requires_positive_reward"
            ),
            "kl_loss_coef": manifest.get("kl_loss_coef"),
        }
        required = {
            "training_profile": expected["training_profile"],
            "actor_positive_reward_advantages_only": expected[
                "actor_positive_reward_advantages_only"
            ],
            "actor_requires_positive_reward": True,
            "kl_loss_coef": 0.0,
        }
        check(
            "pair",
            name,
            "configured_actor_control",
            observed == required,
            observed,
            required,
        )

    observations = {
        "batch_gate": _training_observations(
            protocol,
            batch_curve,
            batch_diagnostics,
            batch_actor_audit,
            batch_final_audit,
        ),
        "positive_advantages": _training_observations(
            protocol,
            positive_curve,
            positive_diagnostics,
            positive_actor_audit,
            positive_final_audit,
        ),
    }
    training_gate = protocol["training_gate_per_arm"]
    for arm, observed in observations.items():
        for key, passed, required in (
            (
                "actor_phase_batches",
                observed["actor_phase_batches"]
                == int(protocol["shared_training"]["actor_phase_batches"]),
                {"exact": protocol["shared_training"]["actor_phase_batches"]},
            ),
            (
                "reward_bearing_actor_batches",
                observed["reward_bearing_actor_batches"]
                >= int(training_gate["minimum_reward_bearing_actor_batches"]),
                {"minimum": training_gate["minimum_reward_bearing_actor_batches"]},
            ),
            (
                "actor_optimizer_updates",
                observed["actor_optimizer_updates"]
                >= int(training_gate["minimum_actor_optimizer_updates"]),
                {"minimum": training_gate["minimum_actor_optimizer_updates"]},
            ),
            (
                "critic_optimizer_updates",
                observed["critic_optimizer_updates"]
                == int(training_gate["critic_optimizer_updates"]),
                {"exact": training_gate["critic_optimizer_updates"]},
            ),
            ("gae_audit_passed", observed["gae_audit_passed"], True),
            (
                "final_schedule_audit_passed",
                observed["final_schedule_audit_passed"],
                True,
            ),
        ):
            check("training", arm, key, passed, observed[key], required)
    check(
        "training",
        "positive_advantages",
        "zero_reward_actor_advantages_masked",
        observations["positive_advantages"][
            "zero_reward_actor_advantages_masked"
        ],
        observations["positive_advantages"][
            "zero_reward_actor_advantages_masked"
        ],
        True,
    )
    check(
        "training",
        "batch_gate",
        "baseline_does_not_apply_trajectory_mask",
        not observations["batch_gate"]["zero_reward_actor_advantages_masked"],
        observations["batch_gate"]["zero_reward_actor_advantages_masked"],
        False,
    )

    dev_gate = protocol["dev_gate_per_arm_vs_sft"]
    dev_metrics: dict[str, dict[str, float]] = {}
    for arm, evaluation, summary in (
        ("batch_gate", batch_eval, batch_summary),
        ("positive_advantages", positive_eval, positive_summary),
    ):
        metrics = {
            "exact_match_rate_delta": float(evaluation["exact_match_rate"])
            - float(baseline_eval["exact_match_rate"]),
            "summary_micro_recall_delta": float(summary["micro_milestone_recall"])
            - float(baseline_summary["micro_milestone_recall"]),
            "invented_plan_token_rate_delta": float(
                summary["invented_plan_token_rate"]
            )
            - float(baseline_summary["invented_plan_token_rate"]),
            "repeated_plan_token_rate_delta": float(
                summary["repeated_plan_token_rate"]
            )
            - float(baseline_summary["repeated_plan_token_rate"]),
        }
        dev_metrics[arm] = metrics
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
        ):
            threshold = float(dev_gate[threshold_key])
            passed = (
                metrics[name] >= threshold
                if kind == "minimum"
                else metrics[name] <= threshold
            )
            check(
                "dev_vs_sft",
                arm,
                name,
                passed,
                metrics[name],
                {kind: threshold},
            )
        for metric in ("invalid_command_rate", "truncated_rate", "early_submit_rate"):
            maximum = float(dev_gate[f"maximum_{metric}"])
            value = float(evaluation[metric])
            check(
                "dev_vs_sft",
                arm,
                metric,
                value <= maximum,
                value,
                {"maximum": maximum},
            )

    pair_gate = protocol["paired_positive_gate_vs_batch_gate"]
    exact_delta = float(positive_eval["exact_match_rate"]) - float(
        batch_eval["exact_match_rate"]
    )
    recall_delta = float(positive_summary["micro_milestone_recall"]) - float(
        batch_summary["micro_milestone_recall"]
    )
    invention_delta = float(positive_summary["invented_plan_token_rate"]) - float(
        batch_summary["invented_plan_token_rate"]
    )
    repetition_delta = float(positive_summary["repeated_plan_token_rate"]) - float(
        batch_summary["repeated_plan_token_rate"]
    )
    summary_token_delta = float(positive_eval["mean_summary_tokens"]) - float(
        batch_eval["mean_summary_tokens"]
    )
    best_capability_improvement = max(exact_delta, recall_delta)
    pair_metrics = {
        "exact_match_rate_delta_positive_minus_batch": exact_delta,
        "summary_micro_recall_delta_positive_minus_batch": recall_delta,
        "invented_plan_token_rate_delta_positive_minus_batch": invention_delta,
        "repeated_plan_token_rate_delta_positive_minus_batch": repetition_delta,
        "mean_summary_token_delta_positive_minus_batch": summary_token_delta,
        "best_exact_or_recall_improvement": best_capability_improvement,
    }
    pair_requirements = (
        (
            "exact_match_rate_delta_positive_minus_batch",
            exact_delta >= -float(pair_gate["maximum_exact_match_rate_regression"]),
            {"minimum": -float(pair_gate["maximum_exact_match_rate_regression"])},
        ),
        (
            "summary_micro_recall_delta_positive_minus_batch",
            recall_delta
            >= -float(pair_gate["maximum_summary_micro_recall_regression"]),
            {
                "minimum": -float(
                    pair_gate["maximum_summary_micro_recall_regression"]
                )
            },
        ),
        (
            "invented_plan_token_rate_delta_positive_minus_batch",
            invention_delta
            <= float(pair_gate["maximum_invented_plan_token_rate_regression"]),
            {"maximum": pair_gate["maximum_invented_plan_token_rate_regression"]},
        ),
        (
            "repeated_plan_token_rate_delta_positive_minus_batch",
            repetition_delta
            <= float(pair_gate["maximum_repeated_plan_token_rate_regression"]),
            {"maximum": pair_gate["maximum_repeated_plan_token_rate_regression"]},
        ),
        (
            "mean_summary_token_delta_positive_minus_batch",
            summary_token_delta
            <= float(pair_gate["maximum_mean_summary_token_increase"]),
            {"maximum": pair_gate["maximum_mean_summary_token_increase"]},
        ),
        (
            "best_exact_or_recall_improvement",
            best_capability_improvement
            >= float(pair_gate["minimum_best_exact_or_recall_improvement"]),
            {"minimum": pair_gate["minimum_best_exact_or_recall_improvement"]},
        ),
    )
    for name, passed, required in pair_requirements:
        check(
            "paired_positive_vs_batch",
            "positive_advantages",
            name,
            passed,
            pair_metrics[name],
            required,
        )

    failed = [
        f"{item['section']}:{item['arm']}:{item['name']}"
        for item in checks
        if not item["passed"]
    ]
    return {
        "schema_version": 1,
        "protocol_name": protocol.get("name"),
        "passed": not failed,
        "failed_checks": failed,
        "checks": checks,
        "training_observations": observations,
        "dev_metrics_vs_sft": dev_metrics,
        "paired_metrics": pair_metrics,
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
        parser.add_argument(f"--{arm}-eval", required=True)
        parser.add_argument(f"--{arm}-summary", required=True)
    parser.add_argument("--stream-comparison", required=True)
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
        _load(args.batch_eval),
        _load(args.batch_summary),
        _load(args.positive_manifest),
        _load(args.positive_curve),
        _load(args.positive_diagnostics),
        _load(args.positive_actor_audit),
        _load(args.positive_final_audit),
        _load(args.positive_eval),
        _load(args.positive_summary),
        _load(args.stream_comparison),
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
