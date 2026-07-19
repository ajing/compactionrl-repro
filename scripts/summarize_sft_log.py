#!/usr/bin/env python3
"""Extract a compact, auditable metric series from a slime SFT log."""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path
from typing import Any


ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
STEP_RE = re.compile(r"model\.py:\d+ - step (\d+): (\{.*\})$")
METRIC_KEYS = (
    "train/loss",
    "train/grad_norm",
    "train/lr-pg_0",
    "train/lr-pg_1",
    "train/global_batch_size",
    "train/step",
)


def parse_metrics(text: str, expected_updates: int | None = None) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for raw_line in text.splitlines():
        line = ANSI_RE.sub("", raw_line)
        match = STEP_RE.search(line)
        if match is None:
            continue
        logged_step = int(match.group(1))
        payload = ast.literal_eval(match.group(2))
        if not isinstance(payload, dict):
            raise ValueError(f"step {logged_step} payload is not a mapping")
        missing = [key for key in METRIC_KEYS if key not in payload]
        if missing:
            raise ValueError(f"step {logged_step} is missing metrics: {missing}")
        if int(payload["train/step"]) != logged_step:
            raise ValueError(
                f"step label/payload mismatch: {logged_step} != {payload['train/step']}"
            )
        records.append(
            {
                "step": logged_step,
                "loss": float(payload["train/loss"]),
                "grad_norm": float(payload["train/grad_norm"]),
                "lr_pg0": float(payload["train/lr-pg_0"]),
                "lr_pg1": float(payload["train/lr-pg_1"]),
                "global_batch_size": int(payload["train/global_batch_size"]),
            }
        )

    steps = [record["step"] for record in records]
    if not records:
        raise ValueError("no slime SFT step metrics found")
    expected_steps = list(range(len(records)))
    if steps != expected_steps:
        raise ValueError(f"SFT steps are not contiguous from zero: {steps}")
    if expected_updates is not None and len(records) != expected_updates:
        raise ValueError(
            f"expected {expected_updates} SFT updates, found {len(records)}"
        )

    return {
        "schema_version": 1,
        "updates": len(records),
        "first": records[0],
        "last": records[-1],
        "min_loss": min(record["loss"] for record in records),
        "max_grad_norm": max(record["grad_norm"] for record in records),
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expected-updates", type=int)
    args = parser.parse_args()
    payload = parse_metrics(
        args.log.read_text(encoding="utf-8"),
        expected_updates=args.expected_updates,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
