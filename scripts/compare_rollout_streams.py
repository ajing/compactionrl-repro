#!/usr/bin/env python3
"""Verify that two training runs consumed the same logical task stream."""

from __future__ import annotations

import argparse
from collections import defaultdict
import glob
import hashlib
import json
from pathlib import Path

from scripts.audit_slime_e2e import load_artifact


def _update(path: str | Path) -> int:
    return int(Path(path).stem.split("_")[-1])


def logical_task_rows_from_artifact(
    artifact: dict[str, object], *, source: str = "<artifact>"
) -> list[dict[str, object]]:
    grouped: dict[int, list[dict[str, object]]] = defaultdict(list)
    for sample in artifact.get("samples", []):
        if sample.get("status") not in {"completed", "truncated"}:
            continue
        metadata = sample.get("metadata") or {}
        task_id = metadata.get("task_id")
        if task_id is None:
            raise ValueError(f"sample in {source} is missing metadata.task_id")
        grouped[int(sample["rollout_id"])].append(sample)
    rows = []
    for rollout_id, samples in sorted(grouped.items()):
        samples = sorted(samples, key=lambda sample: int(sample.get("index") or 0))
        task_ids = {
            str((sample.get("metadata") or {}).get("task_id")) for sample in samples
        }
        if len(task_ids) != 1:
            raise ValueError(
                f"logical rollout {rollout_id} in {source} has task IDs {sorted(task_ids)}"
            )
        trajectory = [
            {
                "index": int(sample.get("index") or 0),
                "status": sample.get("status"),
                "tokens": sample.get("tokens") or [],
                "response": sample.get("response") or "",
                "response_length": int(sample.get("response_length") or 0),
                "loss_mask": sample.get("loss_mask") or [],
                "reward": float(sample.get("reward") or 0.0),
                "segment_kind": (sample.get("metadata") or {}).get(
                    "compactionrl_segment_kind"
                ),
                "segment_order": (sample.get("metadata") or {}).get(
                    "compactionrl_segment_order"
                ),
                "termination_reason": (sample.get("metadata") or {}).get(
                    "compactionrl_termination_reason"
                ),
                "sampling_seeds": (sample.get("metadata") or {}).get(
                    "compactionrl_sampling_seeds"
                ),
            }
            for sample in samples
        ]
        digest = hashlib.sha256(
            json.dumps(
                trajectory,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()
        rows.append(
            {
                "rollout_id": rollout_id,
                "task_id": next(iter(task_ids)),
                "reward": max(
                    (float(sample.get("reward") or 0.0) for sample in samples),
                    default=0.0,
                ),
                "trajectory_sha256": digest,
            }
        )
    return rows


def logical_task_rows(path: str | Path) -> list[dict[str, object]]:
    return logical_task_rows_from_artifact(load_artifact(path), source=str(path))


def logical_task_ids(path: str | Path) -> list[str]:
    return [str(row["task_id"]) for row in logical_task_rows(path)]


def compare_streams(
    base_paths: list[str],
    candidate_paths: list[str],
    *,
    allow_base_superset: bool = False,
    allow_base_contiguous_subset: bool = False,
) -> dict:
    if allow_base_superset and allow_base_contiguous_subset:
        raise ValueError("choose at most one base-superset comparison scope")
    base = {_update(path): logical_task_rows(path) for path in base_paths}
    candidate = {_update(path): logical_task_rows(path) for path in candidate_paths}
    base_updates = sorted(base)
    candidate_updates = sorted(candidate)
    if allow_base_superset:
        if not candidate_updates or candidate_updates != base_updates[: len(candidate_updates)]:
            raise ValueError(
                "candidate rollout updates are not a non-empty prefix of base: "
                f"base={base_updates}, candidate={candidate_updates}"
            )
        compared_updates = candidate_updates
        comparison_scope = "candidate_prefix_of_base"
    elif allow_base_contiguous_subset:
        if not candidate_updates:
            raise ValueError("candidate rollout updates are empty")
        expected_candidate_updates = list(
            range(candidate_updates[0], candidate_updates[-1] + 1)
        )
        if candidate_updates != expected_candidate_updates or not set(
            candidate_updates
        ).issubset(base):
            raise ValueError(
                "candidate rollout updates are not a non-empty contiguous subset "
                f"of base: base={base_updates}, candidate={candidate_updates}"
            )
        compared_updates = candidate_updates
        comparison_scope = "candidate_contiguous_subset_of_base"
    elif set(base) != set(candidate):
        raise ValueError(
            "rollout update sets differ: "
            f"base={base_updates}, candidate={candidate_updates}"
        )
    else:
        compared_updates = base_updates
        comparison_scope = "equal_update_sets"
    updates = []
    for update in compared_updates:
        base_task_ids = [str(row["task_id"]) for row in base[update]]
        candidate_task_ids = [str(row["task_id"]) for row in candidate[update]]
        base_rewards = [float(row["reward"]) for row in base[update]]
        candidate_rewards = [float(row["reward"]) for row in candidate[update]]
        base_trajectories = [str(row["trajectory_sha256"]) for row in base[update]]
        candidate_trajectories = [
            str(row["trajectory_sha256"]) for row in candidate[update]
        ]
        updates.append(
            {
                "update": update,
                "task_ids_match": base_task_ids == candidate_task_ids,
                "outcomes_match": base_rewards == candidate_rewards,
                "trajectories_match": base_trajectories == candidate_trajectories,
                "base_task_ids": base_task_ids,
                "candidate_task_ids": candidate_task_ids,
                "base_positive_task_ids": [
                    task_id
                    for task_id, reward in zip(base_task_ids, base_rewards)
                    if reward > 0
                ],
                "candidate_positive_task_ids": [
                    task_id
                    for task_id, reward in zip(candidate_task_ids, candidate_rewards)
                    if reward > 0
                ],
                "base_trajectory_sha256": base_trajectories,
                "candidate_trajectory_sha256": candidate_trajectories,
            }
        )
    return {
        "schema_version": 1,
        "comparison_scope": comparison_scope,
        "base_updates_available": len(base_updates),
        "candidate_updates_compared": len(candidate_updates),
        "updates": len(updates),
        "logical_tasks": sum(len(row["base_task_ids"]) for row in updates),
        "all_task_streams_match": all(row["task_ids_match"] for row in updates),
        "matching_outcome_updates": sum(row["outcomes_match"] for row in updates),
        "matching_trajectory_updates": sum(
            row["trajectories_match"] for row in updates
        ),
        "all_trajectories_match": all(row["trajectories_match"] for row in updates),
        "by_update": updates,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-rollout-glob", required=True)
    parser.add_argument("--candidate-rollout-glob", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--require-trajectory-match", action="store_true")
    parser.add_argument("--allow-base-superset", action="store_true")
    parser.add_argument("--allow-base-contiguous-subset", action="store_true")
    args = parser.parse_args()
    payload = compare_streams(
        glob.glob(args.base_rollout_glob),
        glob.glob(args.candidate_rollout_glob),
        allow_base_superset=args.allow_base_superset,
        allow_base_contiguous_subset=args.allow_base_contiguous_subset,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["all_task_streams_match"]:
        raise SystemExit("training task streams differ")
    if args.require_trajectory_match and not payload["all_trajectories_match"]:
        raise SystemExit("training trajectories differ")


if __name__ == "__main__":
    main()
