#!/usr/bin/env python3
"""Audit the neutral-value invariant on a deliberately zero-reward RL batch."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def audit(
    curve: dict[str, Any],
    diagnostics: dict[str, Any],
    comparison: dict[str, Any] | None = None,
    tolerance: float = 1e-12,
) -> dict[str, Any]:
    arm = diagnostics["arms"]["run"]
    means = arm["actor_diagnostics"]["means"]
    actor = arm["actor_training"]["first"]
    critic_first = arm["critic"]["first"]
    critic_last = arm["critic"]["last"]

    observed = {
        "task_positive_rewards": curve["total_positive_logical_rollouts"],
        "raw_reward": means["raw_reward"],
        "reward": means["rewards"],
        "value": means["values"],
        "return": means["returns"],
        "advantage": means["advantages"],
        "boundary_gap_mean": means["compactionrl_boundary_value_gap_mean"],
        "boundary_gap_max": means["compactionrl_boundary_value_gap_max"],
        "critic_first_loss": critic_first["value_loss"],
        "critic_first_grad_norm": critic_first["grad_norm"],
        "critic_last_loss": critic_last["value_loss"],
        "critic_last_grad_norm": critic_last["grad_norm"],
        "actor_loss": actor["loss"],
        "actor_pg_loss": actor["pg_loss"],
        "actor_grad_norm": actor["grad_norm"],
    }
    checks = []
    for name, value in observed.items():
        passed = isinstance(value, (int, float)) and math.isfinite(float(value)) and abs(float(value)) <= tolerance
        checks.append({"name": f"zero_{name}", "passed": passed, "observed": value})

    checks.extend(
        [
            {
                "name": "two_critic_updates_observed",
                "passed": arm["critic_update_count"] == 2,
                "observed": arm["critic_update_count"],
            },
            {
                "name": "one_actor_update_observed",
                "passed": arm["actor_update_count"] == 1,
                "observed": arm["actor_update_count"],
            },
        ]
    )
    if comparison is not None:
        checks.extend(
            [
                {
                    "name": "control_task_stream_matches",
                    "passed": comparison.get("all_task_streams_match") is True,
                    "observed": comparison.get("all_task_streams_match"),
                },
                {
                    "name": "control_trajectories_match",
                    "passed": comparison.get("all_trajectories_match") is True,
                    "observed": comparison.get("all_trajectories_match"),
                },
            ]
        )
    failed = [check["name"] for check in checks if not check["passed"]]
    return {
        "schema_version": 1,
        "passed": not failed,
        "tolerance": tolerance,
        "failed_checks": failed,
        "checks": checks,
        "observed": observed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-curve", type=Path, required=True)
    parser.add_argument("--value-diagnostics", type=Path, required=True)
    parser.add_argument("--trajectory-comparison", type=Path)
    parser.add_argument("--tolerance", type=float, default=1e-12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.tolerance) or args.tolerance < 0:
        raise SystemExit("tolerance must be finite and non-negative")
    report = audit(
        _read(args.training_curve),
        _read(args.value_diagnostics),
        _read(args.trajectory_comparison) if args.trajectory_comparison else None,
        tolerance=args.tolerance,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
