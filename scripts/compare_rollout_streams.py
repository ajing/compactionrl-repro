#!/usr/bin/env python3
"""Verify that two training runs consumed the same logical task stream."""

from __future__ import annotations

import argparse
from collections import defaultdict
import glob
import json
from pathlib import Path

from scripts.audit_slime_e2e import load_artifact


def _update(path: str | Path) -> int:
    return int(Path(path).stem.split("_")[-1])


def logical_task_ids(path: str | Path) -> list[str]:
    artifact = load_artifact(path)
    grouped: dict[int, set[str]] = defaultdict(set)
    for sample in artifact.get("samples", []):
        if sample.get("status") not in {"completed", "truncated"}:
            continue
        metadata = sample.get("metadata") or {}
        task_id = metadata.get("task_id")
        if task_id is None:
            raise ValueError(f"sample in {path} is missing metadata.task_id")
        grouped[int(sample["rollout_id"])].add(str(task_id))
    rows = []
    for rollout_id, task_ids in sorted(grouped.items()):
        if len(task_ids) != 1:
            raise ValueError(
                f"logical rollout {rollout_id} in {path} has task IDs {sorted(task_ids)}"
            )
        rows.append(next(iter(task_ids)))
    return rows


def compare_streams(base_paths: list[str], candidate_paths: list[str]) -> dict:
    base = {_update(path): logical_task_ids(path) for path in base_paths}
    candidate = {_update(path): logical_task_ids(path) for path in candidate_paths}
    if set(base) != set(candidate):
        raise ValueError(
            "rollout update sets differ: "
            f"base={sorted(base)}, candidate={sorted(candidate)}"
        )
    updates = []
    for update in sorted(base):
        updates.append(
            {
                "update": update,
                "task_ids_match": base[update] == candidate[update],
                "base_task_ids": base[update],
                "candidate_task_ids": candidate[update],
            }
        )
    return {
        "schema_version": 1,
        "updates": len(updates),
        "logical_tasks": sum(len(row["base_task_ids"]) for row in updates),
        "all_task_streams_match": all(row["task_ids_match"] for row in updates),
        "by_update": updates,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-rollout-glob", required=True)
    parser.add_argument("--candidate-rollout-glob", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    payload = compare_streams(
        glob.glob(args.base_rollout_glob),
        glob.glob(args.candidate_rollout_glob),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["all_task_streams_match"]:
        raise SystemExit("training task streams differ")


if __name__ == "__main__":
    main()
