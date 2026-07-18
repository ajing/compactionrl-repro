#!/usr/bin/env python3
"""Compare two deterministic CompactRL evaluations on identical logical tasks."""

from __future__ import annotations

import argparse
from math import comb
import json
from pathlib import Path
from typing import Any


def mcnemar_exact_p(improved: int, regressed: int) -> float:
    discordant = improved + regressed
    if discordant == 0:
        return 1.0
    tail = sum(comb(discordant, value) for value in range(min(improved, regressed) + 1))
    return min(1.0, 2.0 * tail / (2**discordant))


def compare(base: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    base_rows = {str(row["task_id"]): row for row in base["task_rows"]}
    candidate_rows = {str(row["task_id"]): row for row in candidate["task_rows"]}
    if set(base_rows) != set(candidate_rows):
        missing = sorted(set(base_rows) - set(candidate_rows))
        extra = sorted(set(candidate_rows) - set(base_rows))
        raise ValueError(f"task sets differ: missing={missing}, extra={extra}")

    improved = []
    regressed = []
    unchanged_correct = []
    unchanged_incorrect = []
    task_type_pairs: dict[str, dict[str, int]] = {}
    for task_id in sorted(base_rows):
        before = bool(base_rows[task_id]["exact_match"])
        after = bool(candidate_rows[task_id]["exact_match"])
        task_type = str(base_rows[task_id].get("task_type", "unknown"))
        counts = task_type_pairs.setdefault(
            task_type,
            {"improved": 0, "regressed": 0, "unchanged_correct": 0, "unchanged_incorrect": 0},
        )
        if not before and after:
            improved.append(task_id)
            counts["improved"] += 1
        elif before and not after:
            regressed.append(task_id)
            counts["regressed"] += 1
        elif before:
            unchanged_correct.append(task_id)
            counts["unchanged_correct"] += 1
        else:
            unchanged_incorrect.append(task_id)
            counts["unchanged_incorrect"] += 1

    metrics = (
        "exact_match_rate",
        "accuracy_conditioned_on_compaction",
        "mean_compactions",
        "mean_summary_tokens",
        "invalid_command_rate",
        "early_submit_rate",
        "truncated_rate",
    )
    metric_deltas = {}
    for metric in metrics:
        before = base.get(metric)
        after = candidate.get(metric)
        metric_deltas[metric] = {
            "base": before,
            "candidate": after,
            "delta": after - before if before is not None and after is not None else None,
        }

    return {
        "schema_version": 1,
        "tasks": len(base_rows),
        "base_checkpoint_run_id": base.get("checkpoint_run_id"),
        "candidate_checkpoint_run_id": candidate.get("checkpoint_run_id"),
        "paired_exact_match": {
            "improved": len(improved),
            "regressed": len(regressed),
            "unchanged_correct": len(unchanged_correct),
            "unchanged_incorrect": len(unchanged_incorrect),
            "mcnemar_exact_two_sided_p": mcnemar_exact_p(len(improved), len(regressed)),
        },
        "metric_deltas": metric_deltas,
        "by_task_type": task_type_pairs,
        "improved_task_ids": improved,
        "regressed_task_ids": regressed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    base = json.loads(Path(args.base).read_text(encoding="utf-8"))
    candidate = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    payload = compare(base, candidate)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
