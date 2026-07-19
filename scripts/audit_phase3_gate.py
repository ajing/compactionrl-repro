#!/usr/bin/env python3
"""Evaluate one phase-3 seed against the preregistered training and dev gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


def _passed_check(audit: Mapping[str, Any], name: str) -> bool:
    return any(
        item.get("name") == name and item.get("passed") is True
        for item in audit.get("checks", [])
    )


def audit_seed(
    protocol: Mapping[str, Any],
    baseline_eval: Mapping[str, Any],
    baseline_summary: Mapping[str, Any],
    training_curve: Mapping[str, Any],
    value_diagnostics: Mapping[str, Any],
    final_audit: Mapping[str, Any],
    candidate_eval: Mapping[str, Any],
    candidate_summary: Mapping[str, Any],
    comparison: Mapping[str, Any],
    *,
    actor_batch_audits: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    training_spec = protocol["training"]
    training_gate = protocol["training_gate_per_seed"]
    dev_gate = protocol["dev_gate_per_seed"]
    actor_start = int(training_spec["critic_only_updates"])
    curve_rows = list(training_curve.get("curve", []))
    actor_rows = [row for row in curve_rows if int(row.get("update", -1)) >= actor_start]
    reward_bearing_batches = sum(
        int(row.get("positive_logical_rollouts", 0)) > 0 for row in actor_rows
    )
    diagnostics = value_diagnostics.get("arms", {}).get("run", {})
    actor_updates = int(diagnostics.get("actor_update_count", -1))
    critic_updates = int(diagnostics.get("critic_update_count", -1))

    all_audits = [final_audit, *actor_batch_audits]
    gae_audit_passed = any(
        audit.get("passed") is True
        and _passed_check(audit, "cross_trajectory_gae_numerical_parity")
        for audit in all_audits
    )
    final_schedule_passed = final_audit.get("passed") is True

    paired = comparison["paired_exact_match"]
    accuracy_delta = (
        float(candidate_eval["exact_match_rate"])
        - float(baseline_eval["exact_match_rate"])
    )
    recall_delta = (
        float(candidate_summary["micro_milestone_recall"])
        - float(baseline_summary["micro_milestone_recall"])
    )
    invention_delta = (
        float(candidate_summary["invented_plan_token_rate"])
        - float(baseline_summary["invented_plan_token_rate"])
    )

    checks: list[dict[str, Any]] = []

    def check(section: str, name: str, passed: bool, observed: Any, required: Any) -> None:
        checks.append(
            {
                "section": section,
                "name": name,
                "passed": bool(passed),
                "observed": observed,
                "required": required,
            }
        )

    minimum_batches = int(training_gate["minimum_reward_bearing_actor_batches"])
    minimum_actor_updates = int(training_gate["minimum_actor_optimizer_updates"])
    required_critic_updates = int(training_gate["critic_optimizer_updates"])
    check(
        "training",
        "reward_bearing_actor_batches",
        reward_bearing_batches >= minimum_batches,
        reward_bearing_batches,
        {"minimum": minimum_batches},
    )
    check(
        "training",
        "actor_optimizer_updates",
        actor_updates >= minimum_actor_updates,
        actor_updates,
        {"minimum": minimum_actor_updates},
    )
    check(
        "training",
        "critic_optimizer_updates",
        critic_updates == required_critic_updates,
        critic_updates,
        {"exact": required_critic_updates},
    )
    check(
        "training",
        "remote_actor_batch_gae_audit",
        gae_audit_passed,
        gae_audit_passed,
        True,
    )
    check(
        "training",
        "remote_final_batch_schedule_audit",
        final_schedule_passed,
        final_schedule_passed,
        True,
    )

    minimum_accuracy_delta = float(dev_gate["minimum_exact_match_rate_delta_vs_sft"])
    minimum_recall_delta = float(
        dev_gate["minimum_summary_micro_recall_delta_vs_sft"]
    )
    maximum_invention_delta = float(
        dev_gate["maximum_invented_plan_token_rate_increase_vs_sft"]
    )
    check(
        "dev",
        "exact_match_rate_delta_vs_sft",
        accuracy_delta >= minimum_accuracy_delta,
        accuracy_delta,
        {"minimum": minimum_accuracy_delta},
    )
    check(
        "dev",
        "paired_improvements_exceed_regressions",
        int(paired["improved"]) > int(paired["regressed"]),
        {"improved": paired["improved"], "regressed": paired["regressed"]},
        "improved > regressed",
    )
    check(
        "dev",
        "summary_micro_recall_delta_vs_sft",
        recall_delta >= minimum_recall_delta,
        recall_delta,
        {"minimum": minimum_recall_delta},
    )
    check(
        "dev",
        "invented_plan_token_rate_increase_vs_sft",
        invention_delta <= maximum_invention_delta,
        invention_delta,
        {"maximum": maximum_invention_delta},
    )
    for metric in ("invalid_command_rate", "truncated_rate", "early_submit_rate"):
        maximum = float(dev_gate[f"maximum_{metric}"])
        observed = float(candidate_eval[metric])
        check("dev", metric, observed <= maximum, observed, {"maximum": maximum})

    training_checks = [item for item in checks if item["section"] == "training"]
    dev_checks = [item for item in checks if item["section"] == "dev"]
    failed = [item["name"] for item in checks if not item["passed"]]
    return {
        "schema_version": 1,
        "protocol_name": protocol.get("name"),
        "candidate_checkpoint_run_id": candidate_eval.get("checkpoint_run_id"),
        "passed": not failed,
        "training_passed": all(item["passed"] for item in training_checks),
        "dev_passed": all(item["passed"] for item in dev_checks),
        "failed_checks": failed,
        "checks": checks,
        "summary": {
            "actor_phase_batches": len(actor_rows),
            "reward_bearing_actor_batches": reward_bearing_batches,
            "actor_optimizer_updates": actor_updates,
            "critic_optimizer_updates": critic_updates,
            "exact_match_rate_delta": accuracy_delta,
            "summary_micro_recall_delta": recall_delta,
            "invented_plan_token_rate_delta": invention_delta,
        },
    }


def _load(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--baseline-eval", required=True)
    parser.add_argument("--baseline-summary", required=True)
    parser.add_argument("--training-curve", required=True)
    parser.add_argument("--value-diagnostics", required=True)
    parser.add_argument("--final-audit", required=True)
    parser.add_argument("--actor-batch-audit", action="append", default=[])
    parser.add_argument("--candidate-eval", required=True)
    parser.add_argument("--candidate-summary", required=True)
    parser.add_argument("--comparison", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = audit_seed(
        _load(args.protocol),
        _load(args.baseline_eval),
        _load(args.baseline_summary),
        _load(args.training_curve),
        _load(args.value_diagnostics),
        _load(args.final_audit),
        _load(args.candidate_eval),
        _load(args.candidate_summary),
        _load(args.comparison),
        actor_batch_audits=[_load(path) for path in args.actor_batch_audit],
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
