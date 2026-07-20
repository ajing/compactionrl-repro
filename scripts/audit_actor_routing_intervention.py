#!/usr/bin/env python3
"""Audit the tensor-level boundary of an actor-only routing intervention.

The compared update must come from two deterministic, trajectory-matched runs.
The candidate may zero actor advantages for nonpositive logical trajectories;
raw rewards, value predictions, returns, and actor loss masks must remain equal.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from scripts.audit_slime_e2e import _integer, _vector, load_artifact
from scripts.compare_rollout_streams import logical_task_rows_from_artifact


REQUIRED_FIELDS = (
    "rollout_ids",
    "sample_indices",
    "raw_reward",
    "rewards",
    "values",
    "returns",
    "advantages",
    "loss_masks",
)


def _close(left: Sequence[float], right: Sequence[float], tolerance: float) -> bool:
    return len(left) == len(right) and all(
        abs(a - b) <= tolerance for a, b in zip(left, right)
    )


def _max_error(left: Sequence[float], right: Sequence[float]) -> float | None:
    if len(left) != len(right):
        return None
    return max((abs(a - b) for a, b in zip(left, right)), default=0.0)


def _sample_rows(artifact: Mapping[str, Any]) -> dict[tuple[int, int], dict[str, list[float]]]:
    rollout_data = artifact.get("rollout_data") or {}
    missing = [name for name in REQUIRED_FIELDS if name not in rollout_data]
    if missing:
        raise ValueError(f"train dump is missing fields: {missing}")
    lengths = {name: len(rollout_data[name]) for name in REQUIRED_FIELDS}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"train dump fields are misaligned: {lengths}")

    rows: dict[tuple[int, int], dict[str, list[float]]] = {}
    for position, (rollout_id, sample_index) in enumerate(
        zip(rollout_data["rollout_ids"], rollout_data["sample_indices"])
    ):
        key = (_integer(rollout_id), _integer(sample_index))
        if key in rows:
            raise ValueError(f"duplicate train sample key: {key}")
        rows[key] = {
            field: _vector(rollout_data[field][position])
            for field in REQUIRED_FIELDS
            if field not in {"rollout_ids", "sample_indices"}
        }
    return rows


def audit_intervention(
    control_rollout: Mapping[str, Any],
    candidate_rollout: Mapping[str, Any],
    control_train: Mapping[str, Any],
    candidate_train: Mapping[str, Any],
    *,
    tolerance: float = 5e-5,
    control_reward_threshold: float | None = None,
    candidate_reward_threshold: float = 0.0,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: Any) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    control_trajectories = logical_task_rows_from_artifact(
        dict(control_rollout), source="control rollout"
    )
    candidate_trajectories = logical_task_rows_from_artifact(
        dict(candidate_rollout), source="candidate rollout"
    )
    trajectory_detail = {
        "logical_rollouts": len(control_trajectories),
        "control_task_ids": [row["task_id"] for row in control_trajectories],
        "candidate_task_ids": [row["task_id"] for row in candidate_trajectories],
    }
    check(
        "rollout_trajectories_identical_before_intervention",
        control_trajectories == candidate_trajectories and bool(control_trajectories),
        trajectory_detail,
    )

    control = _sample_rows(control_train)
    candidate = _sample_rows(candidate_train)
    keys_match = set(control) == set(candidate) and bool(control)
    check(
        "train_sample_keys_identical",
        keys_match,
        {"control_samples": len(control), "candidate_samples": len(candidate)},
    )

    comparison_fields = ("raw_reward", "rewards", "values", "returns", "loss_masks")
    field_errors: dict[str, list[dict[str, Any]]] = {
        field: [] for field in comparison_fields
    }
    if keys_match:
        for key in sorted(control):
            for field in comparison_fields:
                left = control[key][field]
                right = candidate[key][field]
                if not _close(left, right, tolerance):
                    field_errors[field].append(
                        {
                            "sample_key": key,
                            "control_length": len(left),
                            "candidate_length": len(right),
                            "max_error": _max_error(left, right),
                        }
                    )
    field_check_names = {
        "raw_reward": "raw_rewards_identical",
        "rewards": "shaped_rewards_identical",
        "values": "value_predictions_identical_before_actor_routing",
        "returns": "returns_identical_after_actor_routing",
        "loss_masks": "actor_loss_masks_identical",
    }
    for field, name in field_check_names.items():
        check(name, keys_match and not field_errors[field], field_errors[field][:20])

    groups: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for key in sorted(candidate):
        groups[key[0]].append(key)

    candidate_enabled_groups = 0
    candidate_disabled_groups = 0
    control_only_enabled_groups = 0
    positive_advantage_errors: list[dict[str, Any]] = []
    candidate_nonpositive_leaks: list[dict[str, Any]] = []
    control_nonpositive_advantage_abs = 0.0
    candidate_nonpositive_return_abs = 0.0
    candidate_nonpositive_enabled_tokens = 0
    if keys_match:
        for rollout_id, group_keys in sorted(groups.items()):
            candidate_enabled = any(
                reward > candidate_reward_threshold
                for key in group_keys
                for reward in candidate[key]["raw_reward"]
            )
            control_enabled = (
                True
                if control_reward_threshold is None
                else any(
                    reward > control_reward_threshold
                    for key in group_keys
                    for reward in control[key]["raw_reward"]
                )
            )
            if candidate_enabled:
                candidate_enabled_groups += 1
            else:
                candidate_disabled_groups += 1
                control_only_enabled_groups += int(control_enabled)
            for key in group_keys:
                control_advantages = control[key]["advantages"]
                candidate_advantages = candidate[key]["advantages"]
                if candidate_enabled:
                    if not _close(control_advantages, candidate_advantages, tolerance):
                        positive_advantage_errors.append(
                            {
                                "sample_key": key,
                                "max_error": _max_error(
                                    control_advantages, candidate_advantages
                                ),
                            }
                        )
                    continue
                leaking = [
                    value
                    for value in candidate_advantages
                    if abs(value) > tolerance
                ]
                if leaking:
                    candidate_nonpositive_leaks.append(
                        {
                            "sample_key": key,
                            "maximum_absolute_advantage": max(map(abs, leaking)),
                        }
                    )
                if control_enabled:
                    control_nonpositive_advantage_abs += sum(
                        abs(value) for value in control_advantages
                    )
                masks = [bool(value) for value in candidate[key]["loss_masks"]]
                returns = candidate[key]["returns"]
                if len(masks) != len(returns):
                    candidate_nonpositive_leaks.append(
                        {
                            "sample_key": key,
                            "error": "candidate loss mask and return lengths differ",
                        }
                    )
                    continue
                for enabled, value in zip(masks, returns):
                    if enabled:
                        candidate_nonpositive_enabled_tokens += 1
                        candidate_nonpositive_return_abs += abs(value)

    mixed_detail = {
        "positive_logical_rollouts": candidate_enabled_groups,
        "nonpositive_logical_rollouts": candidate_disabled_groups,
        "candidate_enabled_logical_rollouts": candidate_enabled_groups,
        "candidate_disabled_logical_rollouts": candidate_disabled_groups,
        "control_only_enabled_logical_rollouts": control_only_enabled_groups,
        "control_reward_threshold": control_reward_threshold,
        "candidate_reward_threshold": candidate_reward_threshold,
    }
    check(
        "mixed_positive_and_nonpositive_logical_rollouts_present",
        candidate_enabled_groups > 0 and candidate_disabled_groups > 0,
        mixed_detail,
    )
    check(
        "positive_actor_advantages_unchanged",
        candidate_enabled_groups > 0 and not positive_advantage_errors,
        positive_advantage_errors[:20],
    )
    check(
        "candidate_nonpositive_actor_advantages_zero",
        candidate_disabled_groups > 0 and not candidate_nonpositive_leaks,
        candidate_nonpositive_leaks[:20],
    )
    check(
        "control_nonpositive_actor_signal_present",
        control_nonpositive_advantage_abs > tolerance,
        {"absolute_advantage_mass": control_nonpositive_advantage_abs},
    )
    check(
        "candidate_nonpositive_critic_targets_preserved",
        candidate_nonpositive_enabled_tokens > 0
        and candidate_nonpositive_return_abs > tolerance,
        {
            "enabled_tokens": candidate_nonpositive_enabled_tokens,
            "absolute_return_mass": candidate_nonpositive_return_abs,
        },
    )
    check(
        "above_threshold_actor_advantages_unchanged",
        candidate_enabled_groups > 0 and not positive_advantage_errors,
        positive_advantage_errors[:20],
    )
    check(
        "candidate_at_or_below_threshold_actor_advantages_zero",
        candidate_disabled_groups > 0 and not candidate_nonpositive_leaks,
        candidate_nonpositive_leaks[:20],
    )
    check(
        "control_only_threshold_actor_signal_present",
        control_only_enabled_groups > 0
        and control_nonpositive_advantage_abs > tolerance,
        {
            "logical_rollouts": control_only_enabled_groups,
            "absolute_advantage_mass": control_nonpositive_advantage_abs,
        },
    )
    check(
        "candidate_below_threshold_critic_targets_preserved",
        candidate_nonpositive_enabled_tokens > 0
        and candidate_nonpositive_return_abs > tolerance,
        {
            "enabled_tokens": candidate_nonpositive_enabled_tokens,
            "absolute_return_mass": candidate_nonpositive_return_abs,
        },
    )

    failed = [item["name"] for item in checks if not item["passed"]]
    return {
        "schema_version": 1,
        "passed": not failed,
        "tolerance": tolerance,
        "control_reward_threshold": control_reward_threshold,
        "candidate_reward_threshold": candidate_reward_threshold,
        "failed_checks": failed,
        "checks": checks,
        "summary": {
            **mixed_detail,
            "train_samples": len(candidate),
            "control_nonpositive_absolute_advantage_mass": (
                control_nonpositive_advantage_abs
            ),
            "candidate_nonpositive_enabled_critic_tokens": (
                candidate_nonpositive_enabled_tokens
            ),
            "candidate_nonpositive_absolute_return_mass": (
                candidate_nonpositive_return_abs
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--control-rollout-dump", required=True)
    parser.add_argument("--candidate-rollout-dump", required=True)
    parser.add_argument("--control-train-dump", required=True)
    parser.add_argument("--candidate-train-dump", required=True)
    parser.add_argument("--tolerance", type=float, default=5e-5)
    parser.add_argument("--control-reward-threshold", type=float)
    parser.add_argument("--candidate-reward-threshold", type=float, default=0.0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    payload = audit_intervention(
        load_artifact(args.control_rollout_dump),
        load_artifact(args.candidate_rollout_dump),
        load_artifact(args.control_train_dump),
        load_artifact(args.candidate_train_dump),
        tolerance=args.tolerance,
        control_reward_threshold=args.control_reward_threshold,
        candidate_reward_threshold=args.candidate_reward_threshold,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise SystemExit("actor-routing intervention audit failed")


if __name__ == "__main__":
    main()
