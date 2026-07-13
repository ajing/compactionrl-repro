#!/usr/bin/env python3
"""Dependency-free behavioral smoke test for joint summary/execution training.

This is deliberately not an LLM benchmark.  It is a two-decision compacted
MDP: a summary policy must preserve one hidden bit, then an execution policy
must act from that summary.  Both receive the same terminal reward.  Freezing
the summary policy is the paper's "without summary training" ablation.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass


def sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponent = math.exp(value)
    return exponent / (1.0 + exponent)


@dataclass
class BinaryPolicy:
    """Bernoulli policy with one logit per binary observation."""

    logits: list[float]

    def probability_one(self, observation: int) -> float:
        return sigmoid(self.logits[observation])

    def sample(self, observation: int, rng: random.Random) -> tuple[int, float]:
        probability = self.probability_one(observation)
        action = int(rng.random() < probability)
        return action, probability

    def update(self, observation: int, action: int, probability: float, advantage: float, learning_rate: float) -> None:
        # d log Bernoulli(action) / d logit = action - p.
        self.logits[observation] += learning_rate * advantage * (action - probability)


def expected_accuracy(summary_policy: BinaryPolicy, execution_policy: BinaryPolicy) -> float:
    accuracy = 0.0
    for hidden in (0, 1):
        p_summary_one = summary_policy.probability_one(hidden)
        for summary in (0, 1):
            p_summary = p_summary_one if summary else 1.0 - p_summary_one
            p_action_one = execution_policy.probability_one(summary)
            p_correct = p_action_one if hidden else 1.0 - p_action_one
            accuracy += 0.5 * p_summary * p_correct
    return accuracy


def run_experiment(
    *,
    seed: int = 7,
    episodes: int = 12_000,
    train_summary: bool = True,
    learning_rate: float = 0.08,
    baseline_rate: float = 0.02,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
) -> dict[str, float | int | bool]:
    rng = random.Random(seed)
    # A tiny information-preserving bias breaks the unidentifiable symmetric
    # solution; RL must still amplify it.  Both ablations start identically.
    summary_policy = BinaryPolicy(logits=[-0.1, 0.1])
    execution_policy = BinaryPolicy(logits=[-0.1, 0.1])
    baseline = 0.5

    initial_accuracy = expected_accuracy(summary_policy, execution_policy)
    for _ in range(episodes):
        hidden = rng.randrange(2)
        summary, summary_probability = summary_policy.sample(hidden, rng)
        action, action_probability = execution_policy.sample(summary, rng)
        reward = float(action == hidden)
        advantage = reward - baseline
        baseline += baseline_rate * (reward - baseline)

        execution_policy.update(summary, action, action_probability, advantage, learning_rate)
        if train_summary:
            # One optimized execution decision follows the summary segment, so
            # N_after=1 in the paper's correction.
            summary_advantage = advantage * (gamma * gae_lambda)
            summary_policy.update(hidden, summary, summary_probability, summary_advantage, learning_rate)

    return {
        "seed": seed,
        "episodes": episodes,
        "summary_training": train_summary,
        "initial_expected_accuracy": initial_accuracy,
        "final_expected_accuracy": expected_accuracy(summary_policy, execution_policy),
        "summary_p1_given_hidden0": summary_policy.probability_one(0),
        "summary_p1_given_hidden1": summary_policy.probability_one(1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--episodes", type=int, default=12_000)
    args = parser.parse_args()
    result = {
        "joint": run_experiment(seed=args.seed, episodes=args.episodes, train_summary=True),
        "frozen_summary": run_experiment(seed=args.seed, episodes=args.episodes, train_summary=False),
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
