#!/usr/bin/env python3
"""Measure actor advantage mass from positive- and zero-reward trajectories."""

from __future__ import annotations

import argparse
from collections import defaultdict
import glob
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from scripts.audit_slime_e2e import _integer, _vector, load_artifact


UPDATE_PATTERN = re.compile(r"train_([0-9]+)_rank_([0-9]+)$")


def summarize_rollout_data(rollout_data: Mapping[str, Any]) -> dict[str, Any]:
    required = ("advantages", "loss_masks", "rewards", "rollout_ids")
    missing = [name for name in required if name not in rollout_data]
    if missing:
        raise ValueError(f"train dump is missing fields: {missing}")
    lengths = {name: len(rollout_data[name]) for name in required}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"train dump fields are misaligned: {lengths}")

    groups: dict[int, list[int]] = defaultdict(list)
    for position, rollout_id in enumerate(rollout_data["rollout_ids"]):
        groups[_integer(rollout_id)].append(position)

    class_rows: dict[str, list[float]] = {
        "positive_reward": [0.0] * 7,
        "zero_reward": [0.0] * 7,
    }
    reward_contract_errors: list[dict[str, Any]] = []
    for rollout_id, positions in sorted(groups.items()):
        rewards = {
            float(_vector(rollout_data["rewards"][position])[0])
            for position in positions
            if _vector(rollout_data["rewards"][position])
        }
        if len(rewards) != 1:
            reward_contract_errors.append(
                {"rollout_id": rollout_id, "rewards": sorted(rewards)}
            )
            continue
        reward = next(iter(rewards))
        class_name = "positive_reward" if reward > 0 else "zero_reward"
        row = class_rows[class_name]
        row[0] += 1
        for position in positions:
            advantages = _vector(rollout_data["advantages"][position])
            loss_mask = [bool(value) for value in _vector(rollout_data["loss_masks"][position])]
            if len(advantages) != len(loss_mask):
                raise ValueError(
                    f"rollout {rollout_id} position {position} has misaligned advantage/mask"
                )
            for advantage, enabled in zip(advantages, loss_mask):
                if not enabled:
                    continue
                row[1] += 1
                row[2] += advantage
                row[3] += abs(advantage)
                row[4] += advantage > 0
                row[5] += advantage < 0
                row[6] += advantage == 0

    if reward_contract_errors:
        raise ValueError(f"logical reward contract errors: {reward_contract_errors[:10]}")

    classes: dict[str, dict[str, Any]] = {}
    for name, row in class_rows.items():
        tokens = int(row[1])
        classes[name] = {
            "logical_rollouts": int(row[0]),
            "policy_tokens": tokens,
            "advantage_sum": row[2],
            "advantage_abs_sum": row[3],
            "mean_advantage": row[2] / tokens if tokens else None,
            "mean_abs_advantage": row[3] / tokens if tokens else None,
            "positive_advantage_tokens": int(row[4]),
            "negative_advantage_tokens": int(row[5]),
            "zero_advantage_tokens": int(row[6]),
            "positive_advantage_fraction": row[4] / tokens if tokens else None,
        }
    total_abs = sum(row["advantage_abs_sum"] for row in classes.values())
    return {
        "classes": classes,
        "logical_rollouts": len(groups),
        "policy_tokens": sum(row["policy_tokens"] for row in classes.values()),
        "zero_reward_absolute_advantage_share": (
            classes["zero_reward"]["advantage_abs_sum"] / total_abs
            if total_abs
            else None
        ),
    }


def _merge(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    merged = {
        name: {
            "logical_rollouts": 0,
            "policy_tokens": 0,
            "advantage_sum": 0.0,
            "advantage_abs_sum": 0.0,
            "positive_advantage_tokens": 0,
            "negative_advantage_tokens": 0,
            "zero_advantage_tokens": 0,
        }
        for name in ("positive_reward", "zero_reward")
    }
    for payload in rows:
        for name, target in merged.items():
            source = payload["classes"][name]
            for key in target:
                target[key] += source[key]
    for target in merged.values():
        tokens = target["policy_tokens"]
        target["mean_advantage"] = (
            target["advantage_sum"] / tokens if tokens else None
        )
        target["mean_abs_advantage"] = (
            target["advantage_abs_sum"] / tokens if tokens else None
        )
        target["positive_advantage_fraction"] = (
            target["positive_advantage_tokens"] / tokens if tokens else None
        )
    total_abs = sum(target["advantage_abs_sum"] for target in merged.values())
    return {
        "classes": merged,
        "logical_rollouts": sum(target["logical_rollouts"] for target in merged.values()),
        "policy_tokens": sum(target["policy_tokens"] for target in merged.values()),
        "zero_reward_absolute_advantage_share": (
            merged["zero_reward"]["advantage_abs_sum"] / total_abs
            if total_abs
            else None
        ),
    }


def summarize_paths(paths: Sequence[str]) -> dict[str, Any]:
    by_artifact = []
    for path in sorted(paths):
        match = UPDATE_PATTERN.search(Path(path).stem)
        payload = summarize_rollout_data(load_artifact(path).get("rollout_data") or {})
        by_artifact.append(
            {
                "path": path,
                "update": int(match.group(1)) if match else None,
                "rank": int(match.group(2)) if match else None,
                **payload,
            }
        )
    return {
        "schema_version": 1,
        "artifacts": len(by_artifact),
        "aggregate": _merge(by_artifact),
        "by_artifact": by_artifact,
        "interpretation_boundary": (
            "Absolute advantage mass is a scalar proxy for policy-loss signal, "
            "not an exact decomposition of parameter-gradient norm."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-glob", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    payload = summarize_paths(glob.glob(args.train_glob))
    if not payload["artifacts"]:
        raise SystemExit("train glob matched no artifacts")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
