#!/usr/bin/env python3
"""Size sparse-reward batches from frozen-actor warm-up observations."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


def probability_at_least(success_probability: float, trials: int, minimum: int) -> float:
    if not 0.0 <= success_probability <= 1.0:
        raise ValueError("success_probability must be in [0, 1]")
    if trials < 0 or not 0 <= minimum <= trials:
        raise ValueError("minimum must be in [0, trials]")
    return sum(
        math.comb(trials, successes)
        * success_probability**successes
        * (1.0 - success_probability) ** (trials - successes)
        for successes in range(minimum, trials + 1)
    )


def design(
    curves: Sequence[Mapping[str, Any]],
    *,
    warmup_updates: int,
    candidate_batch_sizes: Sequence[int],
    actor_batches: int,
    selected_batch_size: int,
    minimum_reward_bearing_actor_batches: int,
) -> dict[str, Any]:
    positives = 0
    logical_rollouts = 0
    sources = []
    for curve in curves:
        warmup = [
            row
            for row in curve.get("curve", [])
            if int(row.get("update", -1)) < warmup_updates
        ]
        source_positives = sum(
            int(row.get("positive_logical_rollouts", 0)) for row in warmup
        )
        source_rollouts = sum(int(row.get("logical_rollouts", 0)) for row in warmup)
        if source_rollouts <= 0:
            raise ValueError("each curve must contain frozen-actor warm-up rollouts")
        positives += source_positives
        logical_rollouts += source_rollouts
        sources.append(
            {
                "warmup_positive_logical_rollouts": source_positives,
                "warmup_logical_rollouts": source_rollouts,
            }
        )
    if positives <= 0:
        raise ValueError("empirical warm-up must contain a positive reward")
    if selected_batch_size not in candidate_batch_sizes:
        raise ValueError("selected_batch_size must be a candidate")

    per_rollout_rate = positives / logical_rollouts
    candidates = []
    for batch_size in candidate_batch_sizes:
        if batch_size <= 0:
            raise ValueError("candidate batch sizes must be positive")
        per_batch = 1.0 - (1.0 - per_rollout_rate) ** batch_size
        candidates.append(
            {
                "rollout_batch_size": batch_size,
                "estimated_reward_bearing_batch_probability": per_batch,
                "estimated_actor_batches_with_reward": actor_batches * per_batch,
                "estimated_probability_at_least_one_reward_bearing_actor_batch": probability_at_least(
                    per_batch, actor_batches, 1
                ),
                "estimated_probability_meeting_minimum_reward_bearing_actor_batches": probability_at_least(
                    per_batch,
                    actor_batches,
                    minimum_reward_bearing_actor_batches,
                ),
            }
        )

    selected = next(
        row for row in candidates if row["rollout_batch_size"] == selected_batch_size
    )
    return {
        "schema_version": 1,
        "empirical_basis": {
            "scope": "critic-only frozen-actor phase from three phase-2 seeds",
            "positive_logical_rollouts": positives,
            "logical_rollouts": logical_rollouts,
            "per_rollout_positive_rate": per_rollout_rate,
            "sources": sources,
        },
        "protocol": {
            "warmup_updates": warmup_updates,
            "actor_phase_batches": actor_batches,
            "selected_rollout_batch_size": selected_batch_size,
            "minimum_reward_bearing_actor_batches": minimum_reward_bearing_actor_batches,
            "maximum_total_updates": warmup_updates + actor_batches,
            "raw_reward_actor_gate": True,
            "locked_test_open_condition": (
                "open only after the predeclared dev and reward-bearing-batch gates pass"
            ),
        },
        "candidate_batch_sizes": candidates,
        "selected_estimate": selected,
        "assumptions": [
            "Per-rollout positives are approximated as independent Bernoulli events at the pooled frozen-actor warm-up rate.",
            "The calculation sizes compute; it is not a confidence interval or a guarantee because tasks, seeds, and on-policy actor changes are correlated.",
            "No phase-2 test result is used in the batch-size calculation.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--curve", action="append", required=True)
    parser.add_argument("--warmup-updates", type=int, default=12)
    parser.add_argument("--candidate-batch-sizes", default="8,16,24,32")
    parser.add_argument("--actor-batches", type=int, default=8)
    parser.add_argument("--selected-batch-size", type=int, default=24)
    parser.add_argument("--minimum-reward-bearing-actor-batches", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    curves = [
        json.loads(Path(path).read_text(encoding="utf-8")) for path in args.curve
    ]
    report = design(
        curves,
        warmup_updates=args.warmup_updates,
        candidate_batch_sizes=[
            int(value) for value in args.candidate_batch_sizes.split(",")
        ],
        actor_batches=args.actor_batches,
        selected_batch_size=args.selected_batch_size,
        minimum_reward_bearing_actor_batches=(
            args.minimum_reward_bearing_actor_batches
        ),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
