#!/usr/bin/env python3
"""Audit one preregistered phase-4 no-KL/reference-KL seed pair."""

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
    no_kl_manifest: Mapping[str, Any],
    no_kl_curve: Mapping[str, Any],
    no_kl_diagnostics: Mapping[str, Any],
    no_kl_actor_audit: Mapping[str, Any],
    no_kl_final_audit: Mapping[str, Any],
    no_kl_eval: Mapping[str, Any],
    no_kl_summary: Mapping[str, Any],
    kl_manifest: Mapping[str, Any],
    kl_curve: Mapping[str, Any],
    kl_diagnostics: Mapping[str, Any],
    kl_actor_audit: Mapping[str, Any],
    kl_final_audit: Mapping[str, Any],
    kl_eval: Mapping[str, Any],
    kl_summary: Mapping[str, Any],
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
        "training_profile",
        "rollout_batch_size",
        "actor_lr",
        "critic_lr",
        "warmstart_run_dir",
        "warmstart_iteration",
        "source_commit",
        "source_tree_sha256",
    )
    mismatches = {
        field: {"no_kl": no_kl_manifest.get(field), "kl_001": kl_manifest.get(field)}
        for field in comparable_fields
        if no_kl_manifest.get(field) != kl_manifest.get(field)
    }
    check("pair", "both", "matched_run_manifests", not mismatches, mismatches, {})
    matching_seed_pairs = [
        pair
        for pair in protocol["seed_pairs"]
        if int(pair["training_seed"]) == int(no_kl_manifest.get("seed", -1))
        and int(pair["rollout_seed"])
        == int(no_kl_manifest.get("rollout_seed", -1))
    ]
    check(
        "pair",
        "both",
        "preregistered_seed_pair",
        len(matching_seed_pairs) == 1,
        {
            "training_seed": no_kl_manifest.get("seed"),
            "rollout_seed": no_kl_manifest.get("rollout_seed"),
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
    check(
        "pair",
        "no_kl",
        "no_kl_coefficient",
        float(no_kl_manifest.get("kl_loss_coef", -1)) == 0.0,
        no_kl_manifest.get("kl_loss_coef"),
        0.0,
    )
    check(
        "pair",
        "kl_001",
        "kl_coefficient",
        float(kl_manifest.get("kl_loss_coef", -1)) == 0.01,
        kl_manifest.get("kl_loss_coef"),
        0.01,
    )

    training_gate = protocol["training_gate_per_arm"]
    observations = {
        "no_kl": _training_observations(
            protocol,
            no_kl_curve,
            no_kl_diagnostics,
            no_kl_actor_audit,
            no_kl_final_audit,
        ),
        "kl_001": _training_observations(
            protocol,
            kl_curve,
            kl_diagnostics,
            kl_actor_audit,
            kl_final_audit,
        ),
    }
    kl_objective = (
        kl_diagnostics.get("arms", {})
        .get("run", {})
        .get("actor_training", {})
        .get("objective_parity")
    ) or {}
    check(
        "training",
        "kl_001",
        "actor_loss_matches_pg_plus_configured_kl",
        kl_objective.get("passed") is True
        and int(kl_objective.get("checked_updates", -1))
        == int(observations["kl_001"]["actor_optimizer_updates"])
        and float(kl_objective.get("expected_kl_loss_coefficient", -1)) == 0.01,
        kl_objective,
        {
            "passed": True,
            "checked_updates": observations["kl_001"]["actor_optimizer_updates"],
            "expected_kl_loss_coefficient": 0.01,
        },
    )
    for arm, observed in observations.items():
        for key, comparator, required in (
            (
                "actor_phase_batches",
                lambda value: value
                == int(protocol["shared_training"]["actor_phase_batches"]),
                {"exact": protocol["shared_training"]["actor_phase_batches"]},
            ),
            (
                "reward_bearing_actor_batches",
                lambda value: value
                >= int(training_gate["minimum_reward_bearing_actor_batches"]),
                {"minimum": training_gate["minimum_reward_bearing_actor_batches"]},
            ),
            (
                "actor_optimizer_updates",
                lambda value: value >= int(training_gate["minimum_actor_optimizer_updates"]),
                {"minimum": training_gate["minimum_actor_optimizer_updates"]},
            ),
            (
                "critic_optimizer_updates",
                lambda value: value == int(training_gate["critic_optimizer_updates"]),
                {"exact": training_gate["critic_optimizer_updates"]},
            ),
            ("gae_audit_passed", bool, True),
            ("final_schedule_audit_passed", bool, True),
        ):
            check("training", arm, key, comparator(observed[key]), observed[key], required)

    dev_gate = protocol["dev_gate_per_arm_vs_sft"]
    dev_metrics: dict[str, dict[str, float]] = {}
    for arm, evaluation, summary in (
        ("no_kl", no_kl_eval, no_kl_summary),
        ("kl_001", kl_eval, kl_summary),
    ):
        metrics = {
            "exact_match_rate_delta": float(evaluation["exact_match_rate"])
            - float(baseline_eval["exact_match_rate"]),
            "summary_micro_recall_delta": float(summary["micro_milestone_recall"])
            - float(baseline_summary["micro_milestone_recall"]),
            "invented_plan_token_rate_delta": float(summary["invented_plan_token_rate"])
            - float(baseline_summary["invented_plan_token_rate"]),
            "repeated_plan_token_rate_delta": float(summary["repeated_plan_token_rate"])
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
            passed = metrics[name] >= threshold if kind == "minimum" else metrics[name] <= threshold
            check("dev_vs_sft", arm, name, passed, metrics[name], {kind: threshold})
        for metric in ("invalid_command_rate", "truncated_rate", "early_submit_rate"):
            maximum = float(dev_gate[f"maximum_{metric}"])
            value = float(evaluation[metric])
            check("dev_vs_sft", arm, metric, value <= maximum, value, {"maximum": maximum})

    pair_gate = protocol["paired_kl_gate_vs_no_kl"]
    exact_delta = float(kl_eval["exact_match_rate"]) - float(no_kl_eval["exact_match_rate"])
    recall_delta = float(kl_summary["micro_milestone_recall"]) - float(
        no_kl_summary["micro_milestone_recall"]
    )
    invention_delta = float(kl_summary["invented_plan_token_rate"]) - float(
        no_kl_summary["invented_plan_token_rate"]
    )
    repetition_delta = float(kl_summary["repeated_plan_token_rate"]) - float(
        no_kl_summary["repeated_plan_token_rate"]
    )
    summary_token_delta = float(kl_eval["mean_summary_tokens"]) - float(
        no_kl_eval["mean_summary_tokens"]
    )
    stability_improvement = max(-invention_delta, -repetition_delta)
    pair_metrics = {
        "exact_match_rate_delta_kl_minus_no_kl": exact_delta,
        "summary_micro_recall_delta_kl_minus_no_kl": recall_delta,
        "invented_plan_token_rate_delta_kl_minus_no_kl": invention_delta,
        "repeated_plan_token_rate_delta_kl_minus_no_kl": repetition_delta,
        "mean_summary_token_delta_kl_minus_no_kl": summary_token_delta,
        "best_invention_or_repetition_improvement": stability_improvement,
    }
    pair_requirements = (
        (
            "exact_match_rate_delta_kl_minus_no_kl",
            exact_delta >= -float(pair_gate["maximum_exact_match_rate_regression"]),
            {"minimum": -float(pair_gate["maximum_exact_match_rate_regression"])},
        ),
        (
            "summary_micro_recall_delta_kl_minus_no_kl",
            recall_delta >= -float(pair_gate["maximum_summary_micro_recall_regression"]),
            {"minimum": -float(pair_gate["maximum_summary_micro_recall_regression"])},
        ),
        (
            "invented_plan_token_rate_delta_kl_minus_no_kl",
            invention_delta
            <= float(pair_gate["maximum_invented_plan_token_rate_regression"]),
            {"maximum": pair_gate["maximum_invented_plan_token_rate_regression"]},
        ),
        (
            "mean_summary_token_delta_kl_minus_no_kl",
            summary_token_delta <= float(pair_gate["maximum_mean_summary_token_increase"]),
            {"maximum": pair_gate["maximum_mean_summary_token_increase"]},
        ),
        (
            "best_invention_or_repetition_improvement",
            stability_improvement
            >= float(pair_gate["minimum_improvement_in_invention_or_repetition_rate"]),
            {"minimum": pair_gate["minimum_improvement_in_invention_or_repetition_rate"]},
        ),
    )
    for name, passed, required in pair_requirements:
        check("paired_kl_vs_no_kl", "kl_001", name, passed, pair_metrics[name], required)

    failed = [f"{item['section']}:{item['arm']}:{item['name']}" for item in checks if not item["passed"]]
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
    for arm in ("no-kl", "kl"):
        parser.add_argument(f"--{arm}-manifest", required=True)
        parser.add_argument(f"--{arm}-curve", required=True)
        parser.add_argument(f"--{arm}-diagnostics", required=True)
        parser.add_argument(f"--{arm}-actor-audit", required=True)
        parser.add_argument(f"--{arm}-final-audit", required=True)
        parser.add_argument(f"--{arm}-eval", required=True)
        parser.add_argument(f"--{arm}-summary", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--stream-comparison", required=True)
    args = parser.parse_args()
    report = audit_pair(
        _load(args.protocol),
        _load(args.baseline_eval),
        _load(args.baseline_summary),
        _load(args.no_kl_manifest),
        _load(args.no_kl_curve),
        _load(args.no_kl_diagnostics),
        _load(args.no_kl_actor_audit),
        _load(args.no_kl_final_audit),
        _load(args.no_kl_eval),
        _load(args.no_kl_summary),
        _load(args.kl_manifest),
        _load(args.kl_curve),
        _load(args.kl_diagnostics),
        _load(args.kl_actor_audit),
        _load(args.kl_final_audit),
        _load(args.kl_eval),
        _load(args.kl_summary),
        _load(args.stream_comparison),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
