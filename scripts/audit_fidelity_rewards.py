#!/usr/bin/env python3
"""Reconstruct scalar fidelity rewards from saved rollout artifacts."""

from __future__ import annotations

import argparse
from collections import defaultdict
import glob
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence

from compactionrl.rewards import (
    aggregate_summary_fidelity,
    observed_ordered_plan_milestones,
    plan_summary_fidelity,
    shape_dense_failure_fidelity_reward,
    shape_terminal_reward,
)
from scripts.audit_slime_e2e import load_artifact


def _close(left: float, right: float) -> bool:
    return math.isclose(float(left), float(right), rel_tol=1e-7, abs_tol=1e-7)


def _reward(sample: Mapping[str, Any]) -> float:
    value = sample.get("reward")
    return float(0.0 if value is None else value)


def _distribution(values: Sequence[float]) -> dict[str, Any]:
    """Return compact threshold and quantile evidence for fidelity routing."""
    ordered = sorted(float(value) for value in values)

    def quantile(fraction: float) -> float | None:
        if not ordered:
            return None
        position = (len(ordered) - 1) * fraction
        lower = int(math.floor(position))
        upper = int(math.ceil(position))
        if lower == upper:
            return ordered[lower]
        weight = position - lower
        return ordered[lower] * (1.0 - weight) + ordered[upper] * weight

    return {
        "count": len(ordered),
        "mean": mean(ordered) if ordered else None,
        "quantiles": {
            "q0": quantile(0.0),
            "q25": quantile(0.25),
            "q50": quantile(0.5),
            "q75": quantile(0.75),
            "q90": quantile(0.9),
            "q100": quantile(1.0),
        },
        "counts_at_or_above": {
            "0.50": sum(value >= 0.50 for value in ordered),
            "0.75": sum(value >= 0.75 for value in ordered),
            "0.90": sum(value >= 0.90 for value in ordered),
            "1.00": sum(value >= 1.00 for value in ordered),
        },
    }


def audit_paths(paths: Sequence[str]) -> dict[str, Any]:
    errors: list[dict[str, Any]] = []
    logical_rollouts = 0
    compacted_logical_rollouts = 0
    summary_segments = 0
    task_successes = 0
    positive_shaped_rewards = 0
    zero_shaped_rewards = 0
    negative_shaped_rewards = 0
    nontrivially_shaped_rewards = 0
    reward_modes: set[str] = set()
    observed_rewards: list[float] = []
    successful_multipliers: list[float] = []
    failed_multipliers: list[float] = []

    for path in sorted(paths):
        artifact = load_artifact(path)
        groups: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
        for sample in artifact.get("samples", []):
            if sample.get("status") not in {"completed", "truncated"}:
                continue
            groups[int(sample["rollout_id"])].append(sample)

        for rollout_id, samples in sorted(groups.items()):
            logical_rollouts += 1
            metadata_rows = [dict(sample.get("metadata") or {}) for sample in samples]
            modes = {str(row.get("compactionrl_summary_reward_mode")) for row in metadata_rows}
            aggregations = {
                str(row.get("compactionrl_summary_reward_aggregation"))
                for row in metadata_rows
            }
            sibling_rewards = {_reward(sample) for sample in samples}
            task_rewards = {
                float(row.get("compactionrl_task_reward", float("nan")))
                for row in metadata_rows
            }
            multipliers = {
                float(row.get("compactionrl_summary_fidelity_multiplier", float("nan")))
                for row in metadata_rows
            }
            identity = {"artifact": path, "rollout_id": rollout_id}
            supported_modes = {
                "ordered_plan_fidelity",
                "ordered_plan_dense_failure_fidelity",
            }
            if len(modes) != 1 or not modes.issubset(supported_modes):
                errors.append({**identity, "error": "reward_mode", "observed": sorted(modes)})
                continue
            reward_mode = next(iter(modes))
            reward_modes.add(reward_mode)
            if aggregations != {"minimum"}:
                errors.append(
                    {**identity, "error": "aggregation", "observed": sorted(aggregations)}
                )
            if len(sibling_rewards) != 1:
                errors.append(
                    {**identity, "error": "sibling_reward_mismatch", "observed": sorted(sibling_rewards)}
                )
                continue
            if len(task_rewards) != 1 or not all(math.isfinite(value) for value in task_rewards):
                errors.append(
                    {**identity, "error": "task_reward_mismatch", "observed": sorted(task_rewards)}
                )
                continue
            if len(multipliers) != 1 or not all(math.isfinite(value) for value in multipliers):
                errors.append(
                    {**identity, "error": "multiplier_mismatch", "observed": sorted(multipliers)}
                )
                continue

            task_reward = next(iter(task_rewards))
            observed_reward = next(iter(sibling_rewards))
            observed_multiplier = next(iter(multipliers))
            task_successes += int(task_reward > 0)
            if task_reward > 0:
                successful_multipliers.append(observed_multiplier)
            else:
                failed_multipliers.append(observed_multiplier)
            positive_shaped_rewards += int(observed_reward > 0)
            zero_shaped_rewards += int(_close(observed_reward, 0.0))
            negative_shaped_rewards += int(observed_reward < 0)
            observed_rewards.append(observed_reward)

            summary_scores: list[float] = []
            summary_samples = [
                sample
                for sample in samples
                if (sample.get("metadata") or {}).get("compactionrl_segment_kind")
                == "summary"
            ]
            summary_segments += len(summary_samples)
            compacted_logical_rollouts += int(bool(summary_samples))
            for sample in summary_samples:
                metadata = dict(sample.get("metadata") or {})
                record = dict(metadata.get("compactionrl_summary_fidelity") or {})
                try:
                    expected = observed_ordered_plan_milestones(
                        str((metadata.get("answer") or {})["plan"]),
                        metadata.get("relevant_event_indices") or (),
                        int(record["records_observed"]),
                    )
                    recomputed = plan_summary_fidelity(str(sample.get("response") or ""), expected)
                except (KeyError, TypeError, ValueError) as error:
                    errors.append(
                        {**identity, "error": "summary_reconstruction_input", "detail": str(error)}
                    )
                    continue
                summary_scores.append(recomputed.f1)
                for key, expected_value in recomputed.as_dict().items():
                    observed_value = record.get(key)
                    if isinstance(expected_value, float):
                        matches = observed_value is not None and _close(
                            float(observed_value), expected_value
                        )
                    else:
                        matches = list(observed_value or []) == list(expected_value)
                    if not matches:
                        errors.append(
                            {
                                **identity,
                                "error": "summary_record_mismatch",
                                "field": key,
                                "observed": observed_value,
                                "expected": expected_value,
                            }
                        )

            expected_multiplier = aggregate_summary_fidelity(
                summary_scores, aggregation="minimum"
            )
            expected_reward = (
                shape_dense_failure_fidelity_reward(
                    task_reward,
                    expected_multiplier,
                )
                if reward_mode == "ordered_plan_dense_failure_fidelity"
                else shape_terminal_reward(task_reward, expected_multiplier)
            )
            if not _close(observed_multiplier, expected_multiplier):
                errors.append(
                    {
                        **identity,
                        "error": "aggregate_multiplier_mismatch",
                        "observed": observed_multiplier,
                        "expected": expected_multiplier,
                    }
                )
            if not _close(observed_reward, expected_reward):
                errors.append(
                    {
                        **identity,
                        "error": "shaped_reward_mismatch",
                        "observed": observed_reward,
                        "expected": expected_reward,
                    }
                )
            nontrivially_shaped_rewards += int(
                not _close(observed_reward, task_reward)
            )

    if not paths:
        errors.append({"error": "no_artifacts"})
    return {
        "schema_version": 1,
        "passed": not errors,
        "artifacts": len(paths),
        "logical_rollouts": logical_rollouts,
        "compacted_logical_rollouts": compacted_logical_rollouts,
        "summary_segments": summary_segments,
        "task_successes": task_successes,
        "positive_shaped_rewards": positive_shaped_rewards,
        "zero_shaped_rewards": zero_shaped_rewards,
        "negative_shaped_rewards": negative_shaped_rewards,
        "nontrivially_shaped_rewards": nontrivially_shaped_rewards,
        "reward_modes": sorted(reward_modes),
        "minimum_shaped_reward": min(observed_rewards) if observed_rewards else None,
        "maximum_shaped_reward": max(observed_rewards) if observed_rewards else None,
        "summary_fidelity_multiplier_distribution": {
            "successful": _distribution(successful_multipliers),
            "failed": _distribution(failed_multipliers),
        },
        "errors": errors[:100],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout-glob", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    payload = audit_paths(glob.glob(args.rollout_glob))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
