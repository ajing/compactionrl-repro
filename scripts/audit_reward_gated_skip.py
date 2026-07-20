#!/usr/bin/env python3
"""Audit an actor update intentionally skipped by the sparse-reward gate."""

from __future__ import annotations

import argparse
from collections import defaultdict
import glob
import json
import math
from pathlib import Path
from typing import Any, Mapping

from scripts.audit_slime_e2e import (
    _file_record,
    _load_grad_norms,
    _to_builtin,
    critic_update_metrics,
    deterministic_training_marker_count,
    load_artifact,
)


def audit_skip(
    manifest: Mapping[str, Any],
    curve: Mapping[str, Any],
    diagnostics: Mapping[str, Any],
    rollout_dump: Mapping[str, Any],
    *,
    grad_norms: Mapping[str, float],
    tracker_values: Mapping[str, str],
    train_log: str,
    rollout_id: int,
    expected_critic_updates: int,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: Any) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": _to_builtin(detail)})

    samples = list(rollout_dump.get("samples", []))
    actor_reward_threshold = float(manifest.get("actor_reward_threshold", 0.0))
    if not math.isfinite(actor_reward_threshold):
        raise ValueError("actor_reward_threshold must be finite")
    grouped_rewards: dict[int, set[float]] = defaultdict(set)
    summary_segments = 0
    compact_rollouts: set[int] = set()
    for sample in samples:
        logical_id = int(sample["rollout_id"])
        grouped_rewards[logical_id].add(float(sample["reward"]))
        metadata = sample.get("metadata") or {}
        if metadata.get("compactionrl_segment_kind") == "summary":
            summary_segments += 1
        if int(metadata.get("compactionrl_compactions_used", 0)) > 0:
            compact_rollouts.add(logical_id)
    group_contract_errors = {
        logical_id: sorted(rewards)
        for logical_id, rewards in grouped_rewards.items()
        if len(rewards) != 1
    }
    logical_rewards = [next(iter(rewards)) for rewards in grouped_rewards.values() if len(rewards) == 1]
    check(
        "rollout_batch_has_no_actor_eligible_reward",
        bool(logical_rewards)
        and not group_contract_errors
        and not any(reward > actor_reward_threshold for reward in logical_rewards),
        {
            "logical_rewards": logical_rewards,
            "actor_reward_threshold": actor_reward_threshold,
            "group_errors": group_contract_errors,
        },
    )
    check(
        "live_compaction_and_summary_segments_observed",
        bool(compact_rollouts) and summary_segments > 0,
        {
            "logical_rollouts": len(grouped_rewards),
            "compact_logical_rollouts": len(compact_rollouts),
            "summary_segments": summary_segments,
        },
    )

    curve_row = next(
        (row for row in curve.get("curve", []) if int(row.get("update", -1)) == rollout_id),
        None,
    )
    check(
        "curve_records_zero_actor_eligible_gate_batch",
        curve_row is not None
        and int(curve_row.get("actor_eligible_logical_rollouts", -1)) == 0,
        curve_row,
    )
    run_diagnostics = diagnostics.get("arms", {}).get("run", {})
    critic_only_steps = int(
        (manifest.get("environment") or {}).get("NUM_CRITIC_ONLY_STEPS", 0)
    )
    expected_actor_updates = sum(
        int(row.get("actor_eligible_logical_rollouts", 0)) > 0
        for row in curve.get("curve", [])
        if int(row.get("update", -1)) >= critic_only_steps
    )
    check(
        "actor_optimizer_update_count_matches_reward_bearing_actor_batches",
        int(run_diagnostics.get("actor_update_count", -1)) == expected_actor_updates,
        {
            "critic_only_steps": critic_only_steps,
            "expected": expected_actor_updates,
            "observed": run_diagnostics.get("actor_update_count"),
        },
    )
    check(
        "configured_critic_updates_completed",
        int(run_diagnostics.get("critic_update_count", -1)) == expected_critic_updates,
        {
            "expected": expected_critic_updates,
            "observed": run_diagnostics.get("critic_update_count"),
        },
    )

    actor_grad_norms = [
        float(value) for name, value in grad_norms.items() if "actor" in name.lower()
    ]
    critic_grad_norms = [
        float(value) for name, value in grad_norms.items() if "critic" in name.lower()
    ]
    check("actor_gradient_artifact_absent", not actor_grad_norms, actor_grad_norms)
    check(
        "critic_gradient_is_finite_and_nonzero",
        bool(critic_grad_norms)
        and all(math.isfinite(value) for value in critic_grad_norms)
        and any(value > 0 for value in critic_grad_norms),
        critic_grad_norms,
    )
    check(
        "actor_and_critic_checkpoint_trackers_aligned_after_skip",
        len(tracker_values) >= 2 and len(set(tracker_values.values())) == 1,
        tracker_values,
    )
    reward_gated_profiles = {
        "ordered_plan_phase2_reward_gated",
        "ordered_plan_phase3_reward_gated",
        "ordered_plan_phase4_reward_gated",
        "ordered_plan_phase5_reward_gated",
        "ordered_plan_phase5_positive_advantages",
        "ordered_plan_phase6_reward_gated",
        "ordered_plan_phase6_positive_advantages",
        "ordered_plan_phase7_reward_gated",
        "ordered_plan_phase7_fidelity_reward",
        "ordered_plan_phase8_reward_gated",
        "ordered_plan_phase8_dense_failure_fidelity",
        "ordered_plan_phase9_dense_signed",
        "ordered_plan_phase9_dense_positive_advantages",
        "ordered_plan_phase10_any_success",
        "ordered_plan_phase10_perfect_fidelity",
        "ordered_plan_phase11_summary_kl",
    }
    check(
        "reward_gate_enabled_in_run_manifest",
        manifest.get("training_profile") in reward_gated_profiles
        and manifest.get("actor_requires_positive_reward") is True,
        {
            "training_profile": manifest.get("training_profile"),
            "actor_requires_positive_reward": manifest.get(
                "actor_requires_positive_reward"
            ),
        },
    )

    critic_metrics = critic_update_metrics(train_log)
    check(
        "train_log_contains_all_critic_updates",
        len(critic_metrics) == expected_critic_updates,
        {"expected": expected_critic_updates, "observed": len(critic_metrics)},
    )
    if manifest.get("deterministic_training"):
        marker_count = deterministic_training_marker_count(train_log)
        check(
            "actor_and_critic_deterministic_training_mode_observed",
            marker_count >= 2,
            marker_count,
        )

    failed = [item["name"] for item in checks if not item["passed"]]
    return {
        "schema_version": 1,
        "audit_kind": "reward_gated_actor_skip",
        "passed": not failed,
        "failed_checks": failed,
        "checks": checks,
        "summary": {
            "rollout_id": rollout_id,
            "logical_rollouts": len(grouped_rewards),
            "positive_logical_rollouts": sum(reward > 0 for reward in logical_rewards),
            "summary_segments": summary_segments,
            "actor_grad_norms": actor_grad_norms,
            "critic_grad_norms": critic_grad_norms,
            "critic_update_count": len(critic_metrics),
            "gae_parity_status": "not_available_actor_train_dump_absent",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-manifest", required=True)
    parser.add_argument("--training-curve", required=True)
    parser.add_argument("--value-diagnostics", required=True)
    parser.add_argument("--rollout-dump", required=True)
    parser.add_argument("--grad-norm-glob", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--train-log", required=True)
    parser.add_argument("--rollout-id", type=int, required=True)
    parser.add_argument("--expected-critic-updates", type=int, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    checkpoint_paths = [
        path for path in sorted(Path(args.checkpoint_dir).rglob("*")) if path.is_file()
    ]
    tracker_paths = [
        path for path in checkpoint_paths if path.name == "latest_checkpointed_iteration.txt"
    ]
    tracker_values = {
        str(path): path.read_text(encoding="utf-8").strip() for path in tracker_paths
    }
    grad_norm_paths = [Path(path) for path in sorted(glob.glob(args.grad_norm_glob))]
    report = audit_skip(
        json.loads(Path(args.run_manifest).read_text(encoding="utf-8")),
        json.loads(Path(args.training_curve).read_text(encoding="utf-8")),
        json.loads(Path(args.value_diagnostics).read_text(encoding="utf-8")),
        load_artifact(args.rollout_dump),
        grad_norms=_load_grad_norms(args.grad_norm_glob),
        tracker_values=tracker_values,
        train_log=Path(args.train_log).read_text(encoding="utf-8", errors="replace"),
        rollout_id=args.rollout_id,
        expected_critic_updates=args.expected_critic_updates,
    )
    report["artifact_inventory"] = {
        "run_manifest": _file_record(args.run_manifest),
        "training_curve": _file_record(args.training_curve),
        "value_diagnostics": _file_record(args.value_diagnostics),
        "rollout_dump": _file_record(args.rollout_dump),
        "train_log": _file_record(args.train_log),
        "grad_norms": [_file_record(path) for path in grad_norm_paths],
        "checkpoint_trackers": [_file_record(path) for path in tracker_paths],
        "checkpoint_tree": {
            "file_count": len(checkpoint_paths),
            "total_bytes": sum(path.stat().st_size for path in checkpoint_paths),
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
