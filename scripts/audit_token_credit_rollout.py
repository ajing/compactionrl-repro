#!/usr/bin/env python3
"""Audit Phase-14 token-local credit directly from a saved rollout batch."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping

from scripts.audit_slime_e2e import _to_builtin, load_artifact


def audit_payload(payload: Mapping[str, Any], tolerance: float = 1e-6) -> dict:
    errors = []
    summary_segments = 0
    execution_segments = 0
    occurrence_counts = {"supported": 0, "repeated": 0, "unsupported": 0}
    positive_tokens = 0
    negative_tokens = 0
    absolute_raw_mass = 0.0

    for sample in payload.get("samples", []):
        metadata = sample.get("metadata") or {}
        train_metadata = sample.get("train_metadata") or {}
        kind = str(metadata.get("compactionrl_segment_kind", "unknown"))
        sample_index = sample.get("index")
        if kind == "execution":
            execution_segments += 1
            if "compactionrl_summary_token_credit" in train_metadata:
                errors.append(f"execution sample {sample_index} carries token credit")
            continue
        if kind != "summary":
            continue
        summary_segments += 1
        raw_credit = [
            float(value)
            for value in _to_builtin(
                train_metadata.get("compactionrl_summary_token_credit", [])
            )
        ]
        response_length = int(sample.get("response_length", -1))
        if len(raw_credit) != response_length:
            errors.append(
                f"summary sample {sample_index} credit length {len(raw_credit)} "
                f"!= response length {response_length}"
            )
            continue
        if any(not math.isfinite(value) or not -1 <= value <= 1 for value in raw_credit):
            errors.append(f"summary sample {sample_index} has invalid raw credit")
            continue

        records = metadata.get("compactionrl_summary_token_credit_records") or []
        covered: set[int] = set()
        for record in records:
            occurrence_kind = str(record.get("kind"))
            if occurrence_kind not in occurrence_counts:
                errors.append(
                    f"summary sample {sample_index} has unknown occurrence kind "
                    f"{occurrence_kind!r}"
                )
                continue
            occurrence_counts[occurrence_kind] += 1
            positions = [int(position) for position in record.get("token_positions", [])]
            if (
                not positions
                or any(position < 0 or position >= response_length for position in positions)
                or covered.intersection(positions)
            ):
                errors.append(
                    f"summary sample {sample_index} has invalid or overlapping positions"
                )
                continue
            covered.update(positions)
            observed_mass = sum(raw_credit[position] for position in positions)
            expected_mass = float(record["total_raw_credit"])
            if abs(observed_mass - expected_mass) > tolerance:
                errors.append(
                    f"summary sample {sample_index} occurrence mass "
                    f"{observed_mass:.6g} != {expected_mass:.6g}"
                )
        if any(
            abs(value) > tolerance
            for position, value in enumerate(raw_credit)
            if position not in covered
        ):
            errors.append(
                f"summary sample {sample_index} has credit outside plan occurrences"
            )
        positive_tokens += sum(value > 0 for value in raw_credit)
        negative_tokens += sum(value < 0 for value in raw_credit)
        absolute_raw_mass += sum(abs(value) for value in raw_credit)

    passed = (
        summary_segments > 0
        and execution_segments > 0
        and occurrence_counts["supported"] > 0
        and occurrence_counts["repeated"] > 0
        and occurrence_counts["unsupported"] > 0
        and positive_tokens > 0
        and negative_tokens > 0
        and not errors
    )
    return {
        "schema_version": 1,
        "passed": passed,
        "summary_segments": summary_segments,
        "execution_segments": execution_segments,
        "occurrence_counts": occurrence_counts,
        "positive_credit_tokens": positive_tokens,
        "negative_credit_tokens": negative_tokens,
        "absolute_raw_credit_mass": absolute_raw_mass,
        "errors": errors[:50],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout-dump", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = audit_payload(load_artifact(args.rollout_dump))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
