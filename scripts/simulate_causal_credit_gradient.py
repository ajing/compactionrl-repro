#!/usr/bin/env python3
"""Toy policy-gradient check for occurrence-local versus causal-prefix credit."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def update_chosen_probability(
    probability: float,
    *,
    advantage: float,
    learning_rate: float,
) -> float:
    """Apply one exact two-action log-softmax policy-gradient update."""

    if not 0.0 < probability < 1.0:
        raise ValueError("probability must be strictly inside (0, 1)")
    logit_gap = math.log(probability / (1.0 - probability))
    updated_gap = logit_gap + 2.0 * learning_rate * advantage * (
        1.0 - probability
    )
    return 1.0 / (1.0 + math.exp(-updated_gap))


def simulate(
    *,
    steps: int = 20,
    learning_rate: float = 0.1,
    initial_duplicate_probability: float = 0.8,
    initial_correct_milestone_probability: float = 0.95,
) -> dict:
    if steps <= 0:
        raise ValueError("steps must be positive")
    schemes = {
        "occurrence_local": {
            "duplicate_field_advantage": 0.0,
            "correct_milestone_advantage": -1.0,
        },
        "marker_gated_causal_prefix": {
            "duplicate_field_advantage": -0.75,
            "correct_milestone_advantage": -0.25,
        },
    }
    results = {}
    for name, advantages in schemes.items():
        duplicate = initial_duplicate_probability
        correct = initial_correct_milestone_probability
        trajectory = []
        for step in range(1, steps + 1):
            duplicate = update_chosen_probability(
                duplicate,
                advantage=advantages["duplicate_field_advantage"],
                learning_rate=learning_rate,
            )
            correct = update_chosen_probability(
                correct,
                advantage=advantages["correct_milestone_advantage"],
                learning_rate=learning_rate,
            )
            trajectory.append(
                {
                    "step": step,
                    "duplicate_field_probability": duplicate,
                    "correct_milestone_probability": correct,
                }
            )
        results[name] = {
            **advantages,
            "total_negative_event_mass": sum(advantages.values()),
            "final_duplicate_field_probability": duplicate,
            "final_correct_milestone_probability": correct,
            "trajectory": trajectory,
        }
    return {
        "schema_version": 1,
        "claim_boundary": (
            "Analytic two-decision gradient-direction check, not an empirical "
            "language-model learning result."
        ),
        "settings": {
            "steps": steps,
            "learning_rate": learning_rate,
            "initial_duplicate_probability": initial_duplicate_probability,
            "initial_correct_milestone_probability": (
                initial_correct_milestone_probability
            ),
        },
        "schemes": results,
        "checks": {
            "event_mass_equal": all(
                abs(result["total_negative_event_mass"] + 1.0) < 1e-12
                for result in results.values()
            ),
            "causal_prefix_reduces_duplicate_more": (
                results["marker_gated_causal_prefix"][
                    "final_duplicate_field_probability"
                ]
                < results["occurrence_local"]["final_duplicate_field_probability"]
            ),
            "causal_prefix_preserves_correct_identity_more": (
                results["marker_gated_causal_prefix"][
                    "final_correct_milestone_probability"
                ]
                > results["occurrence_local"]["final_correct_milestone_probability"]
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    args = parser.parse_args()
    report = simulate(steps=args.steps, learning_rate=args.learning_rate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(0 if all(report["checks"].values()) else 1)


if __name__ == "__main__":
    main()
