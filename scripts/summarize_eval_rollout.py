#!/usr/bin/env python3
"""Summarize a fixed held-out CompactRL evaluation dump by logical task."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

from scripts.audit_slime_e2e import load_artifact


def summarize_eval(path: str | Path) -> dict[str, Any]:
    artifact = load_artifact(path)
    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for sample in artifact.get("samples", []):
        groups[int(sample["rollout_id"])].append(sample)

    task_rows = []
    reason_counts: Counter[str] = Counter()
    total_actions = 0
    total_invalid_commands = 0
    for rollout_id, samples in sorted(groups.items()):
        samples.sort(key=lambda sample: int(sample["index"]))
        metadata = [sample.get("metadata") or {} for sample in samples]
        first = metadata[0]
        reward = max(float(sample.get("reward") or 0.0) for sample in samples)
        compactions = max(int(item.get("compactionrl_compactions_used", 0)) for item in metadata)
        action_count = max(int(item.get("compactionrl_action_count", 0)) for item in metadata)
        invalid_commands = max(
            int(item.get("compactionrl_invalid_command_count", 0)) for item in metadata
        )
        termination_reason = str(first.get("compactionrl_termination_reason", "unknown"))
        summary_segments = [
            sample
            for sample in samples
            if (sample.get("metadata") or {}).get("compactionrl_segment_kind") == "summary"
        ]
        summary_tokens = sum(int(sample.get("response_length", 0)) for sample in summary_segments)
        statuses = {str(sample.get("status", "unknown")) for sample in samples}
        total_actions += action_count
        total_invalid_commands += invalid_commands
        reason_counts[termination_reason] += 1
        task_rows.append(
            {
                "rollout_id": rollout_id,
                "task_id": str(first.get("task_id", first.get("id", "unknown"))),
                "task_type": str(first.get("task_type", "unknown")),
                "reward": reward,
                "exact_match": reward > 0,
                "compactions": compactions,
                "summary_segments": len(summary_segments),
                "summary_tokens": summary_tokens,
                "action_count": action_count,
                "invalid_commands": invalid_commands,
                "termination_reason": termination_reason,
                "early_submit": bool(first.get("compactionrl_early_submit", False)),
                "end_observed": bool(first.get("compactionrl_end_observed", False)),
                "records_observed": int(first.get("compactionrl_records_observed", 0)),
                "truncated": "truncated" in statuses,
            }
        )

    by_task_type: dict[str, dict[str, int | float]] = {}
    for task_type in sorted({row["task_type"] for row in task_rows}):
        rows = [row for row in task_rows if row["task_type"] == task_type]
        positives = sum(bool(row["exact_match"]) for row in rows)
        by_task_type[task_type] = {
            "tasks": len(rows),
            "exact_matches": positives,
            "exact_match_rate": positives / len(rows) if rows else 0.0,
        }

    compact_rows = [row for row in task_rows if int(row["compactions"]) > 0]
    positives = sum(bool(row["exact_match"]) for row in task_rows)
    compact_positives = sum(bool(row["exact_match"]) for row in compact_rows)
    return {
        "schema_version": 1,
        "rollout_dump": str(path),
        "tasks": len(task_rows),
        "exact_matches": positives,
        "exact_match_rate": positives / len(task_rows) if task_rows else None,
        "compacted_tasks": len(compact_rows),
        "compacted_exact_matches": compact_positives,
        "accuracy_conditioned_on_compaction": (
            compact_positives / len(compact_rows) if compact_rows else None
        ),
        "mean_compactions": (
            sum(int(row["compactions"]) for row in task_rows) / len(task_rows)
            if task_rows
            else None
        ),
        "mean_summary_tokens": (
            sum(int(row["summary_tokens"]) for row in task_rows) / len(task_rows)
            if task_rows
            else None
        ),
        "invalid_command_rate": (
            total_invalid_commands / total_actions if total_actions else None
        ),
        "early_submit_rate": (
            sum(bool(row["early_submit"]) for row in task_rows) / len(task_rows)
            if task_rows
            else None
        ),
        "truncated_rate": (
            sum(bool(row["truncated"]) for row in task_rows) / len(task_rows)
            if task_rows
            else None
        ),
        "termination_reasons": dict(sorted(reason_counts.items())),
        "by_task_type": by_task_type,
        "task_rows": task_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout-dump", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--checkpoint-run-id", required=True)
    args = parser.parse_args()

    payload = summarize_eval(args.rollout_dump)
    payload.update(
        {
            "arm": args.arm,
            "split": args.split,
            "checkpoint_run_id": args.checkpoint_run_id,
        }
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
