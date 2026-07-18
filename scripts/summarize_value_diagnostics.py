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


CRITIC_PATTERN = re.compile(
    r"train/critic-value_loss': ([0-9.eE+-]+).*?"
    r"train/critic-grad_norm': ([0-9.eE+-]+)"
)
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


def summarize_log(path: str | Path, *, critic_only_steps: int = 50) -> dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    critic_updates = [
        {"value_loss": float(loss), "grad_norm": float(grad)}
        for loss, grad in CRITIC_PATTERN.findall(text)
    ]
    actor_records: list[dict[str, float]] = []
    for line in text.splitlines():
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

    warmup_critic_updates = critic_updates[: critic_only_steps * 2]
    joint_critic_updates = critic_updates[critic_only_steps * 2 :]
    diagnostic_keys = tuple(key.removeprefix("rollout/") for key in VALUE_KEYS)
    return {
        "train_log": str(path),
        "critic_update_count": len(critic_updates),
        "critic": {
            "first": critic_updates[0] if critic_updates else None,
            "last": critic_updates[-1] if critic_updates else None,
            "warmup_mean_value_loss": _mean(warmup_critic_updates, "value_loss"),
            "joint_mean_value_loss": _mean(joint_critic_updates, "value_loss"),
            "warmup_last_10_mean_value_loss": _mean(
                warmup_critic_updates[-10:], "value_loss"
            ),
            "joint_last_10_mean_value_loss": _mean(
                joint_critic_updates[-10:], "value_loss"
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
    args = parser.parse_args()

    result = {"schema_version": 1, "arms": {}}
    for item in args.train_log:
        arm, separator, path = item.partition("=")
        if not separator or not arm or not path:
            parser.error(f"invalid --train-log value: {item!r}")
        result["arms"][arm] = summarize_log(
            path, critic_only_steps=args.critic_only_steps
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
