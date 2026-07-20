#!/usr/bin/env python3
"""Summarize logical-task reward and compaction rates across slime updates."""

from __future__ import annotations

import argparse
from collections import defaultdict
import glob
import json
from pathlib import Path

from scripts.audit_slime_e2e import load_artifact


def summarize_rollout(path: str, *, actor_reward_threshold: float = 0.0) -> dict:
    artifact = load_artifact(path)
    groups = defaultdict(list)
    for sample in artifact.get("samples", []):
        if sample.get("status") not in {"completed", "truncated"}:
            continue
        groups[int(sample["rollout_id"])].append(sample)
    positive = 0
    actor_eligible = 0
    zero = 0
    negative = 0
    task_successes = 0
    reward_sum = 0.0
    fidelity_multiplier_sum = 0.0
    compact = 0
    positive_compact = 0
    summary_segments = 0
    logical_by_task_type = defaultdict(int)
    positive_by_task_type = defaultdict(int)
    task_successes_by_task_type = defaultdict(int)
    for samples in groups.values():
        reward = max(float(sample.get("reward") or 0.0) for sample in samples)
        metadata = [sample.get("metadata") or {} for sample in samples]
        task_reward = max(
            float(item.get("compactionrl_task_reward", reward)) for item in metadata
        )
        fidelity_multiplier = min(
            float(item.get("compactionrl_summary_fidelity_multiplier", 1.0))
            for item in metadata
        )
        task_type = str(metadata[0].get("task_type", "unknown"))
        is_compact = any(int(item.get("compactionrl_compactions_used", 0)) > 0 for item in metadata)
        positive += int(reward > 0)
        actor_eligible += int(reward > actor_reward_threshold)
        zero += int(reward == 0)
        negative += int(reward < 0)
        task_successes += int(task_reward > 0)
        reward_sum += reward
        fidelity_multiplier_sum += fidelity_multiplier
        compact += int(is_compact)
        positive_compact += int(reward > 0 and is_compact)
        summary_segments += sum(
            (sample.get("metadata") or {}).get("compactionrl_segment_kind") == "summary"
            for sample in samples
        )
        logical_by_task_type[task_type] += 1
        positive_by_task_type[task_type] += int(reward > 0)
        task_successes_by_task_type[task_type] += int(task_reward > 0)
    total = len(groups)
    update = int(Path(path).stem.split("_")[-1])
    return {
        "update": update,
        "logical_rollouts": total,
        "positive_logical_rollouts": positive,
        "actor_eligible_logical_rollouts": actor_eligible,
        "actor_reward_threshold": actor_reward_threshold,
        "zero_reward_logical_rollouts": zero,
        "negative_reward_logical_rollouts": negative,
        "task_successes": task_successes,
        "exact_match_rate": task_successes / total if total else None,
        "mean_shaped_reward": reward_sum / total if total else None,
        "mean_summary_fidelity_multiplier": (
            fidelity_multiplier_sum / total if total else None
        ),
        "compact_logical_rollouts": compact,
        "positive_compact_logical_rollouts": positive_compact,
        "summary_training_segments": summary_segments,
        "logical_by_task_type": dict(sorted(logical_by_task_type.items())),
        "positive_by_task_type": dict(sorted(positive_by_task_type.items())),
        "task_successes_by_task_type": dict(
            sorted(task_successes_by_task_type.items())
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout-glob", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--actor-reward-threshold", type=float, default=0.0)
    args = parser.parse_args()
    curve = sorted(
        (
            summarize_rollout(
                path, actor_reward_threshold=args.actor_reward_threshold
            )
            for path in glob.glob(args.rollout_glob)
        ),
        key=lambda item: item["update"],
    )
    payload = {
        "schema_version": 1,
        "arm": args.arm,
        "updates": len(curve),
        "actor_reward_threshold": args.actor_reward_threshold,
        "curve": curve,
        "mean_exact_match": (
            sum(item["exact_match_rate"] for item in curve) / len(curve) if curve else None
        ),
        "total_positive_logical_rollouts": sum(
            item["positive_logical_rollouts"] for item in curve
        ),
        "total_actor_eligible_logical_rollouts": sum(
            item["actor_eligible_logical_rollouts"] for item in curve
        ),
        "total_zero_reward_logical_rollouts": sum(
            item["zero_reward_logical_rollouts"] for item in curve
        ),
        "total_negative_reward_logical_rollouts": sum(
            item["negative_reward_logical_rollouts"] for item in curve
        ),
        "total_task_successes": sum(item["task_successes"] for item in curve),
        "mean_shaped_reward": (
            sum(item["mean_shaped_reward"] for item in curve) / len(curve)
            if curve
            else None
        ),
        "mean_summary_fidelity_multiplier": (
            sum(item["mean_summary_fidelity_multiplier"] for item in curve)
            / len(curve)
            if curve
            else None
        ),
        "total_positive_by_task_type": {
            task_type: sum(item["positive_by_task_type"].get(task_type, 0) for item in curve)
            for task_type in sorted(
                {key for item in curve for key in item["logical_by_task_type"]}
            )
        },
        "total_task_successes_by_task_type": {
            task_type: sum(
                item["task_successes_by_task_type"].get(task_type, 0)
                for item in curve
            )
            for task_type in sorted(
                {key for item in curve for key in item["logical_by_task_type"]}
            )
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
