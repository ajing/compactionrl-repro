#!/usr/bin/env python3
"""Summarize critic and post-warmup value diagnostics from slime logs."""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
from pathlib import Path
from statistics import fmean
from typing import Any


CRITIC_LINE_PATTERN = re.compile(r"critic-step(?:\s+([0-9]+))?:\s*(\{.*\})")
ACTOR_LINE_PATTERN = re.compile(r"(?:model\.py:\d+\s+-\s+)?step\s+([0-9]+):\s*(\{.*\})")
ROLLOUT_PATTERN = re.compile(r"rollout ([0-9]+): (\{.*\})")
VALUE_KEYS = (
    "rollout/rewards",
    "rollout/raw_reward",
    "rollout/values",
    "rollout/advantages",
    "rollout/returns",
    "rollout/compactionrl_value_mask_sums",
    "rollout/compactionrl_boundary_value_gap_mean",
    "rollout/compactionrl_boundary_value_gap_max",
    "rollout/compactionrl_value_explained_variance",
)


def _finite_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _mean(records: list[dict[str, float]], key: str) -> float | None:
    values = [record[key] for record in records if key in record]
    return fmean(values) if values else None


def _max(records: list[dict[str, float]], key: str) -> float | None:
    return max((record[key] for record in records if key in record), default=None)


def summarize_log(
    path: str | Path,
    *,
    critic_only_steps: int = 50,
    expected_kl_loss_coefficient: float | None = None,
    expected_entropy_loss_coefficient: float = 0.0,
    objective_tolerance: float = 1e-6,
) -> dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    critic_updates: list[dict[str, float]] = []
    actor_updates: list[dict[str, float]] = []
    actor_records: list[dict[str, float]] = []
    for line in text.splitlines():
        critic_match = CRITIC_LINE_PATTERN.search(line)
        if critic_match:
            try:
                critic_metrics = ast.literal_eval(critic_match.group(2))
            except (SyntaxError, ValueError):
                critic_metrics = {}
            critic_record = {
                name: value
                for name, key in (
                    ("value_loss", "train/critic-value_loss"),
                    ("value_clipfrac", "train/critic-value_clipfrac"),
                    ("grad_norm", "train/critic-grad_norm"),
                    ("lr", "train/critic-lr-pg_0"),
                )
                if (value := _finite_float(critic_metrics.get(key))) is not None
            }
            step = _finite_float(critic_metrics.get("train/step"))
            if step is None and critic_match.group(1) is not None:
                step = float(critic_match.group(1))
            if step is not None:
                critic_record["step"] = int(step)
            if "value_loss" in critic_record and "grad_norm" in critic_record:
                critic_updates.append(critic_record)

        actor_match = ACTOR_LINE_PATTERN.search(line)
        if actor_match and "critic-step" not in line:
            try:
                actor_metrics = ast.literal_eval(actor_match.group(2))
            except (SyntaxError, ValueError):
                actor_metrics = {}
            actor_record = {
                name: value
                for name, key in (
                    ("loss", "train/loss"),
                    ("pg_loss", "train/pg_loss"),
                    ("entropy_loss", "train/entropy_loss"),
                    ("pg_clipfrac", "train/pg_clipfrac"),
                    ("ppo_kl", "train/ppo_kl"),
                    ("kl_loss", "train/kl_loss"),
                    (
                        "summary_kl_token_fraction",
                        "train/summary_kl_token_fraction",
                    ),
                    ("rollout_logprob_abs_diff", "train/train_rollout_logprob_abs_diff"),
                    ("grad_norm", "train/grad_norm"),
                    ("lr", "train/lr-pg_0"),
                )
                if (value := _finite_float(actor_metrics.get(key))) is not None
            }
            actor_record["step"] = int(actor_match.group(1))
            if "loss" in actor_record and "grad_norm" in actor_record:
                actor_updates.append(actor_record)

        match = ROLLOUT_PATTERN.search(line)
        if not match:
            continue
        try:
            metrics = ast.literal_eval(match.group(2))
        except (SyntaxError, ValueError):
            continue
        record: dict[str, float] = {"update": int(match.group(1))}
        for key in VALUE_KEYS:
            value = _finite_float(metrics.get(key))
            if value is not None:
                record[key.removeprefix("rollout/")] = value
        if "compactionrl_value_explained_variance" in record:
            actor_records.append(record)

    if critic_updates and all("step" in record for record in critic_updates):
        warmup_critic_updates = [
            record for record in critic_updates if record["step"] < critic_only_steps
        ]
        joint_critic_updates = [
            record for record in critic_updates if record["step"] >= critic_only_steps
        ]
        phase_split = "train_step"
    else:
        warmup_critic_updates = critic_updates[: critic_only_steps * 2]
        joint_critic_updates = critic_updates[critic_only_steps * 2 :]
        phase_split = "positional_two_updates_per_rollout"
    diagnostic_keys = tuple(key.removeprefix("rollout/") for key in VALUE_KEYS)
    objective_residuals: list[float] = []
    if expected_kl_loss_coefficient is not None:
        for record in actor_updates:
            required = ("loss", "pg_loss", "kl_loss")
            if not all(key in record for key in required):
                continue
            if expected_entropy_loss_coefficient and "entropy_loss" not in record:
                continue
            expected_loss = (
                record["pg_loss"]
                - expected_entropy_loss_coefficient * record.get("entropy_loss", 0.0)
                + expected_kl_loss_coefficient * record["kl_loss"]
            )
            objective_residuals.append(record["loss"] - expected_loss)
    learning_rates = sorted({record["lr"] for record in critic_updates if "lr" in record})
    return {
        "train_log": str(path),
        "critic_update_count": len(critic_updates),
        "critic": {
            "first": critic_updates[0] if critic_updates else None,
            "last": critic_updates[-1] if critic_updates else None,
            "phase_split": phase_split,
            "learning_rates": learning_rates,
            "mean_grad_norm": _mean(critic_updates, "grad_norm"),
            "max_grad_norm": max(
                (record["grad_norm"] for record in critic_updates), default=None
            ),
            "warmup_mean_value_loss": _mean(warmup_critic_updates, "value_loss"),
            "warmup_mean_grad_norm": _mean(warmup_critic_updates, "grad_norm"),
            "warmup_max_grad_norm": max(
                (record["grad_norm"] for record in warmup_critic_updates),
                default=None,
            ),
            "joint_mean_value_loss": _mean(joint_critic_updates, "value_loss"),
            "joint_mean_grad_norm": _mean(joint_critic_updates, "grad_norm"),
            "joint_max_grad_norm": max(
                (record["grad_norm"] for record in joint_critic_updates),
                default=None,
            ),
            "warmup_last_10_mean_value_loss": _mean(
                warmup_critic_updates[-10:], "value_loss"
            ),
            "joint_last_10_mean_value_loss": _mean(
                joint_critic_updates[-10:], "value_loss"
            ),
        },
        "actor_update_count": len(actor_updates),
        "actor_training": {
            "first": actor_updates[0] if actor_updates else None,
            "last": actor_updates[-1] if actor_updates else None,
            "learning_rates": sorted(
                {record["lr"] for record in actor_updates if "lr" in record}
            ),
            "mean_grad_norm": _mean(actor_updates, "grad_norm"),
            "max_grad_norm": _max(actor_updates, "grad_norm"),
            "mean_rollout_logprob_abs_diff": _mean(
                actor_updates, "rollout_logprob_abs_diff"
            ),
            "max_rollout_logprob_abs_diff": _max(
                actor_updates, "rollout_logprob_abs_diff"
            ),
            "mean_pg_clipfrac": _mean(actor_updates, "pg_clipfrac"),
            "mean_kl_loss": _mean(actor_updates, "kl_loss"),
            "max_kl_loss": _max(actor_updates, "kl_loss"),
            "mean_summary_kl_token_fraction": _mean(
                actor_updates, "summary_kl_token_fraction"
            ),
            "min_summary_kl_token_fraction": min(
                (
                    record["summary_kl_token_fraction"]
                    for record in actor_updates
                    if "summary_kl_token_fraction" in record
                ),
                default=None,
            ),
            "max_summary_kl_token_fraction": _max(
                actor_updates, "summary_kl_token_fraction"
            ),
            "objective_parity": (
                {
                    "checked_updates": len(objective_residuals),
                    "expected_kl_loss_coefficient": expected_kl_loss_coefficient,
                    "expected_entropy_loss_coefficient": (
                        expected_entropy_loss_coefficient
                    ),
                    "max_abs_residual": max(
                        (abs(value) for value in objective_residuals), default=None
                    ),
                    "mean_abs_residual": (
                        fmean(abs(value) for value in objective_residuals)
                        if objective_residuals
                        else None
                    ),
                    "tolerance": objective_tolerance,
                    "passed": bool(objective_residuals)
                    and max(abs(value) for value in objective_residuals)
                    <= objective_tolerance,
                }
                if expected_kl_loss_coefficient is not None
                else None
            ),
        },
        "actor_diagnostic_count": len(actor_records),
        "actor_diagnostics": {
            "first": actor_records[0] if actor_records else None,
            "last": actor_records[-1] if actor_records else None,
            "means": {key: _mean(actor_records, key) for key in diagnostic_keys},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-log",
        action="append",
        required=True,
        metavar="ARM=PATH",
        help="Repeat for each experiment arm.",
    )
    parser.add_argument("--critic-only-steps", type=int, default=50)
    parser.add_argument("--expected-kl-loss-coefficient", type=float)
    parser.add_argument(
        "--expected-entropy-loss-coefficient", type=float, default=0.0
    )
    parser.add_argument("--objective-tolerance", type=float, default=1e-6)
    parser.add_argument("--output")
    args = parser.parse_args()

    result = {"schema_version": 1, "arms": {}}
    for item in args.train_log:
        arm, separator, path = item.partition("=")
        if not separator or not arm or not path:
            parser.error(f"invalid --train-log value: {item!r}")
        result["arms"][arm] = summarize_log(
            path,
            critic_only_steps=args.critic_only_steps,
            expected_kl_loss_coefficient=args.expected_kl_loss_coefficient,
            expected_entropy_loss_coefficient=args.expected_entropy_loss_coefficient,
            objective_tolerance=args.objective_tolerance,
        )
    serialized = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
