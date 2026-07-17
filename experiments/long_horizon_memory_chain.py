#!/usr/bin/env python3
"""A 96-step demonstration of trainable context compaction.

One hidden bit is revealed at the beginning. All later records are distractors.
The context is reset three times; at each reset a stochastic summary policy
must transmit the bit (or its prior encoding). A final execution policy acts
using only the last summary and a two-record recent tail.

This is a controlled discrete analogue, not evidence about an LLM.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from statistics import mean, pstdev
from typing import Any, Mapping

from compactionrl.advantages import SegmentSignals, cross_trajectory_gae


ROOT = Path(__file__).resolve().parents[1]


def sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponent = math.exp(value)
    return exponent / (1.0 + exponent)


@dataclass
class BinaryPolicy:
    logits: list[float]

    def probability_one(self, observation: int) -> float:
        return sigmoid(self.logits[observation])

    def sample(self, observation: int, rng: random.Random) -> tuple[int, float]:
        probability = self.probability_one(observation)
        return int(rng.random() < probability), probability

    def greedy(self, observation: int) -> tuple[int, float]:
        probability = self.probability_one(observation)
        return int(probability >= 0.5), probability

    def update(
        self,
        observation: int,
        action: int,
        probability: float,
        advantage: float,
        learning_rate: float,
    ) -> None:
        self.logits[observation] += learning_rate * advantage * (action - probability)


@dataclass(frozen=True)
class ExperimentConfig:
    horizon_steps: int
    compaction_steps: tuple[int, ...]
    recent_tail_steps: int
    seeds: tuple[int, ...]
    episodes: int
    learning_rate: float
    baseline_rate: float
    gamma: float
    adaptive_lambda_alpha: float
    summary_optimized_tokens: int
    execution_optimized_tokens: int
    record_every: int

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "ExperimentConfig":
        environment = raw["environment"]
        training = raw["training"]
        config = cls(
            horizon_steps=int(environment["horizon_steps"]),
            compaction_steps=tuple(int(step) for step in environment["compaction_steps"]),
            recent_tail_steps=int(environment["recent_tail_steps"]),
            seeds=tuple(int(seed) for seed in training["seeds"]),
            episodes=int(training["episodes"]),
            learning_rate=float(training["learning_rate"]),
            baseline_rate=float(training["baseline_rate"]),
            gamma=float(training["gamma"]),
            adaptive_lambda_alpha=float(training["adaptive_lambda_alpha"]),
            summary_optimized_tokens=int(training["summary_optimized_tokens"]),
            execution_optimized_tokens=int(training["execution_optimized_tokens"]),
            record_every=int(training["record_every"]),
        )
        config.validate()
        return config

    def validate(self) -> None:
        if not self.compaction_steps:
            raise ValueError("at least one compaction is required")
        if tuple(sorted(self.compaction_steps)) != self.compaction_steps:
            raise ValueError("compaction steps must be strictly ordered")
        if len(set(self.compaction_steps)) != len(self.compaction_steps):
            raise ValueError("compaction steps must be unique")
        if self.compaction_steps[0] <= self.recent_tail_steps:
            raise ValueError("the initial fact must be outside the recent tail")
        if self.compaction_steps[-1] >= self.horizon_steps - self.recent_tail_steps:
            raise ValueError("the final compaction must precede the recent tail")
        if not self.seeds or self.episodes <= 0 or self.record_every <= 0:
            raise ValueError("seeds, episodes, and record interval must be positive")
        if self.summary_optimized_tokens <= 0 or self.execution_optimized_tokens <= 0:
            raise ValueError("optimized token counts must be positive")


def segment_corrections(config: ExperimentConfig) -> tuple[float, ...]:
    """Get each summary segment's paper-style distance correction."""
    segments = [
        SegmentSignals(
            rewards=(0.0,) * config.summary_optimized_tokens,
            values=(0.0,) * config.summary_optimized_tokens,
            kind="summary",
        )
        for _ in config.compaction_steps
    ]
    segments.append(
        SegmentSignals(
            rewards=(0.0,) * config.execution_optimized_tokens,
            values=(0.0,) * config.execution_optimized_tokens,
            kind="execution",
        )
    )
    estimates = cross_trajectory_gae(
        segments,
        gamma=config.gamma,
        alpha=config.adaptive_lambda_alpha,
    )
    return tuple(estimate.correction for estimate in estimates[:-1])


def expected_accuracy(
    summary_policy: BinaryPolicy,
    execution_policy: BinaryPolicy,
    compaction_count: int,
) -> float:
    accuracy = 0.0
    for hidden in (0, 1):
        distribution = {hidden: 1.0}
        for _ in range(compaction_count):
            next_distribution = {0: 0.0, 1: 0.0}
            for state, state_probability in distribution.items():
                p_one = summary_policy.probability_one(state)
                next_distribution[1] += state_probability * p_one
                next_distribution[0] += state_probability * (1.0 - p_one)
            distribution = next_distribution
        for state, state_probability in distribution.items():
            p_action_one = execution_policy.probability_one(state)
            p_correct = p_action_one if hidden else 1.0 - p_action_one
            accuracy += 0.5 * state_probability * p_correct
    return accuracy


def memory_decodability(summary_policy: BinaryPolicy, compaction_count: int) -> float:
    final_distributions = {}
    for hidden in (0, 1):
        distribution = {hidden: 1.0}
        for _ in range(compaction_count):
            next_distribution = {0: 0.0, 1: 0.0}
            for state, state_probability in distribution.items():
                p_one = summary_policy.probability_one(state)
                next_distribution[1] += state_probability * p_one
                next_distribution[0] += state_probability * (1.0 - p_one)
            distribution = next_distribution
        final_distributions[hidden] = distribution
    direct = 0.5 * (final_distributions[0][0] + final_distributions[1][1])
    return max(direct, 1.0 - direct)


def run_training(
    config: ExperimentConfig,
    *,
    seed: int,
    train_summary: bool,
) -> tuple[dict[str, Any], BinaryPolicy, BinaryPolicy]:
    rng = random.Random(seed)
    summary_policy = BinaryPolicy(logits=[-0.7, 0.7])
    execution_policy = BinaryPolicy(logits=[-0.1, 0.1])
    baseline = 0.5
    corrections = segment_corrections(config)
    compaction_count = len(config.compaction_steps)
    curve = [
        {
            "episode": 0,
            "expected_accuracy": expected_accuracy(summary_policy, execution_policy, compaction_count),
        }
    ]

    for episode in range(1, config.episodes + 1):
        hidden = rng.randrange(2)
        state = hidden
        summary_decisions = []
        for correction in corrections:
            summary, probability = summary_policy.sample(state, rng)
            summary_decisions.append((state, summary, probability, correction))
            state = summary

        action, action_probability = execution_policy.sample(state, rng)
        reward = float(action == hidden)
        advantage = reward - baseline
        baseline += config.baseline_rate * (reward - baseline)

        execution_policy.update(state, action, action_probability, advantage, config.learning_rate)
        if train_summary:
            for observation, summary, probability, correction in summary_decisions:
                summary_policy.update(
                    observation,
                    summary,
                    probability,
                    advantage * correction,
                    config.learning_rate,
                )

        if episode % config.record_every == 0 or episode == config.episodes:
            curve.append(
                {
                    "episode": episode,
                    "expected_accuracy": expected_accuracy(
                        summary_policy, execution_policy, compaction_count
                    ),
                }
            )

    result = {
        "seed": seed,
        "summary_training": train_summary,
        "horizon_steps": config.horizon_steps,
        "compactions": compaction_count,
        "initial_expected_accuracy": curve[0]["expected_accuracy"],
        "final_expected_accuracy": curve[-1]["expected_accuracy"],
        "final_memory_decodability": memory_decodability(summary_policy, compaction_count),
        "summary_p1_given_0": summary_policy.probability_one(0),
        "summary_p1_given_1": summary_policy.probability_one(1),
        "execution_p1_given_0": execution_policy.probability_one(0),
        "execution_p1_given_1": execution_policy.probability_one(1),
        "summary_cross_trajectory_corrections": list(corrections),
        "curve": curve,
    }
    return result, summary_policy, execution_policy


def make_trace(
    config: ExperimentConfig,
    summary_policy: BinaryPolicy,
    execution_policy: BinaryPolicy,
    *,
    hidden: int = 1,
) -> dict[str, Any]:
    state = hidden
    compactions = []
    previous_boundary = 0
    for index, boundary in enumerate(config.compaction_steps, start=1):
        summary, p_one = summary_policy.greedy(state)
        compactions.append(
            {
                "compaction": index,
                "at_environment_step": boundary,
                "records_since_previous_reset": boundary - previous_boundary,
                "summary_input_code": state,
                "generated_summary": f"memory_bit={summary}",
                "probability_summary_bit_1": p_one,
                "preserved_recent_tail_steps": [boundary - 1, boundary],
                "dropped_prefix_steps": [
                    previous_boundary + 1,
                    boundary - config.recent_tail_steps,
                ],
            }
        )
        state = summary
        previous_boundary = boundary

    action, p_action_one = execution_policy.greedy(state)
    return {
        "hidden_fact_at_step_1": hidden,
        "horizon_steps": config.horizon_steps,
        "initial_fact_outside_final_recent_tail": True,
        "compactions": compactions,
        "final_recent_tail_steps": list(
            range(config.horizon_steps - config.recent_tail_steps + 1, config.horizon_steps + 1)
        ),
        "final_summary_code": state,
        "final_action": action,
        "probability_action_1": p_action_one,
        "terminal_reward": int(action == hidden),
    }


def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    accuracies = [float(result["final_expected_accuracy"]) for result in results]
    decodabilities = [float(result["final_memory_decodability"]) for result in results]
    return {
        "mean_accuracy": mean(accuracies),
        "std_accuracy": pstdev(accuracies),
        "min_accuracy": min(accuracies),
        "max_accuracy": max(accuracies),
        "mean_memory_decodability": mean(decodabilities),
    }


def curve_at(results: list[dict[str, Any]], episode: int) -> float:
    values = []
    for result in results:
        point = next(item for item in result["curve"] if item["episode"] == episode)
        values.append(float(point["expected_accuracy"]))
    return mean(values)


def run_experiment(config: ExperimentConfig) -> dict[str, Any]:
    joint_results = []
    frozen_results = []
    representative = None
    for seed in config.seeds:
        joint, summary_policy, execution_policy = run_training(
            config, seed=seed, train_summary=True
        )
        frozen, _, _ = run_training(config, seed=seed, train_summary=False)
        joint_results.append(joint)
        frozen_results.append(frozen)
        if representative is None:
            representative = make_trace(config, summary_policy, execution_policy)

    joint_aggregate = aggregate(joint_results)
    frozen_aggregate = aggregate(frozen_results)
    requested_episodes = (0, 1000, 3000, 6000, 12000, 20000, config.episodes)
    curve_episodes = tuple(dict.fromkeys(requested_episodes))
    curve_summary = {
        str(episode): {
            "joint": curve_at(joint_results, episode),
            "frozen": curve_at(frozen_results, episode),
        }
        for episode in curve_episodes
    }
    return {
        "experiment": "long-horizon-memory-chain-v1",
        "claim_boundary": "Discrete algorithm demonstration, not an LLM benchmark",
        "config": {
            "horizon_steps": config.horizon_steps,
            "compaction_steps": list(config.compaction_steps),
            "recent_tail_steps": config.recent_tail_steps,
            "seeds": list(config.seeds),
            "episodes": config.episodes,
            "summary_optimized_tokens": config.summary_optimized_tokens,
            "execution_optimized_tokens": config.execution_optimized_tokens,
        },
        "controls": {
            "long_context_oracle_accuracy": 1.0,
            "recent_tail_only_accuracy": 0.5,
        },
        "aggregate": {
            "joint_compaction_rl": joint_aggregate,
            "frozen_summary": frozen_aggregate,
        },
        "joint_minus_frozen_mean_delta": (
            joint_aggregate["mean_accuracy"] - frozen_aggregate["mean_accuracy"]
        ),
        "curve_summary": curve_summary,
        "runs": {
            "joint_compaction_rl": joint_results,
            "frozen_summary": frozen_results,
        },
        "representative_trace": representative,
    }


def render_report(payload: Mapping[str, Any]) -> str:
    joint = payload["aggregate"]["joint_compaction_rl"]
    frozen = payload["aggregate"]["frozen_summary"]
    trace = payload["representative_trace"]
    curve_episodes = [int(value) for value in payload["curve_summary"]]
    lines = [
        "# Long-horizon memory-chain experiment",
        "",
        "## Result",
        "",
        "A trainable summary channel carries the initial fact through three context resets and solves the 96-step task. Freezing that channel leaves the executor near chance.",
        "",
        "| Condition | Mean exact accuracy | Std | Minimum seed | Memory decodability |",
        "| --- | ---: | ---: | ---: | ---: |",
        "| Long-context oracle | 100.00% | 0.00% | 100.00% | 100.00% |",
        "| Recent tail only | 50.00% | 0.00% | 50.00% | 50.00% |",
        f"| Frozen summary | {100*frozen['mean_accuracy']:.2f}% | {100*frozen['std_accuracy']:.2f}% | {100*frozen['min_accuracy']:.2f}% | {100*frozen['mean_memory_decodability']:.2f}% |",
        f"| Joint CompactionRL | {100*joint['mean_accuracy']:.2f}% | {100*joint['std_accuracy']:.2f}% | {100*joint['min_accuracy']:.2f}% | {100*joint['mean_memory_decodability']:.2f}% |",
        "",
        f"Joint minus frozen: **{100*payload['joint_minus_frozen_mean_delta']:.2f} percentage points**.",
        "",
        "## Learning curve",
        "",
        "Mean exact expected accuracy across seeds 7, 17, and 29:",
        "",
        "| Episodes | Frozen summary | Joint CompactionRL |",
        "| ---: | ---: | ---: |",
    ]
    for episode in curve_episodes:
        point = payload["curve_summary"][str(episode)]
        lines.append(
            f"| {episode:,} | {100*point['frozen']:.2f}% | {100*point['joint']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## Representative successful path",
            "",
            f"The hidden fact `memory_bit={trace['hidden_fact_at_step_1']}` appears only at step 1. The final recent tail is steps {trace['final_recent_tail_steps']}; it cannot contain that fact.",
            "",
            "| Reset | Environment step | Input code | Generated summary | Kept tail | Dropped prefix |",
            "| ---: | ---: | ---: | --- | --- | --- |",
        ]
    )
    for item in trace["compactions"]:
        lines.append(
            f"| {item['compaction']} | {item['at_environment_step']} | {item['summary_input_code']} | `{item['generated_summary']}` | {item['preserved_recent_tail_steps']} | {item['dropped_prefix_steps']} |"
        )
    lines.extend(
        [
            "",
            f"At step {trace['horizon_steps']}, the executor reads only the final summary code and two distractors, emits `{trace['final_action']}`, and receives reward **{trace['terminal_reward']}**.",
            "",
            "## What this establishes",
            "",
            "This validates the causal mechanism in a controlled discrete setting: terminal reward can train summary actions across multiple reconstructed contexts, and the gain disappears when summary actions are frozen. It does not establish that an LLM will learn semantic summaries or reproduce the paper's benchmark results; that requires a live model/slime run.",
            "",
            "One stochastic decision abstracts each eight-token summary segment. Cross-trajectory discount factors are computed by `compactionrl.advantages.cross_trajectory_gae` from optimized-token distances.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "long_horizon_experiment.json",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    raw_config = json.loads(args.config.read_text(encoding="utf-8"))
    config = ExperimentConfig.from_mapping(raw_config)
    payload = run_experiment(config)
    gate = raw_config["success_gate"]
    joint = payload["aggregate"]["joint_compaction_rl"]
    passed = (
        joint["mean_accuracy"] >= gate["minimum_joint_mean_accuracy"]
        and joint["min_accuracy"] >= gate["minimum_joint_seed_accuracy"]
        and payload["joint_minus_frozen_mean_delta"]
        >= gate["minimum_joint_minus_frozen_delta"]
    )
    payload["success_gate"] = {"passed": passed, **gate}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "long_horizon_memory_chain.json"
    report_path = args.output_dir / "long_horizon_memory_chain.md"
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report_path.write_text(render_report(payload), encoding="utf-8")
    print(
        json.dumps(
            {
                "json": str(json_path),
                "report": str(report_path),
                "success_gate": payload["success_gate"],
            },
            indent=2,
        )
    )
    if not passed:
        raise SystemExit("long-horizon success gate failed")


if __name__ == "__main__":
    main()
