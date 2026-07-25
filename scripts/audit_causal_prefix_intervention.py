#!/usr/bin/env python3
"""Audit an exact paired causal-prefix token-credit intervention."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

from scripts.audit_slime_e2e import _integer, _vector, load_artifact


INVARIANT_FIELDS = (
    "raw_reward",
    "rewards",
    "values",
    "returns",
    "loss_masks",
)


def _train_rows(payload: Mapping[str, Any]) -> dict[int, dict[str, list[float]]]:
    data = payload.get("rollout_data")
    if not isinstance(data, Mapping):
        raise ValueError("train artifact is missing rollout_data")
    required = (
        "sample_indices",
        "advantages",
        "compactionrl_summary_token_credit_offsets",
        *INVARIANT_FIELDS,
    )
    missing = [field for field in required if field not in data]
    if missing:
        raise ValueError(f"train artifact is missing fields: {missing}")
    rows = {}
    for position, value in enumerate(data["sample_indices"]):
        index = _integer(value)
        if index in rows:
            raise ValueError(f"duplicate train sample index: {index}")
        rows[index] = {
            field: _vector(data[field][position])
            for field in required
            if field != "sample_indices"
        }
    return rows


def _rollout_credit(payload: Mapping[str, Any]) -> tuple[dict[int, list[float]], dict]:
    rows = {}
    selected_events = 0
    selected_prefix_tokens = 0
    relocated_raw_mass = 0.0
    for sample in payload.get("samples", []):
        index = int(sample["index"])
        train_metadata = sample.get("train_metadata") or {}
        raw = train_metadata.get("compactionrl_summary_token_credit")
        if raw is not None:
            rows[index] = [float(value) for value in _vector(raw)]
        metadata = sample.get("metadata") or {}
        for record in metadata.get("compactionrl_summary_token_credit_records") or []:
            prefix = record.get("causal_prefix_token_positions") or []
            fraction = float(record.get("negative_event_prefix_fraction", 0.0))
            if prefix:
                selected_events += 1
                selected_prefix_tokens += len(prefix)
                relocated_raw_mass += fraction
    return rows, {
        "selected_events": selected_events,
        "selected_prefix_tokens": selected_prefix_tokens,
        "relocated_raw_mass": relocated_raw_mass,
    }


def _max_error(left: list[float], right: list[float]) -> float | None:
    if len(left) != len(right):
        return None
    return max((abs(a - b) for a, b in zip(left, right)), default=0.0)


def audit(
    control_train: Mapping[str, Any],
    candidate_train: Mapping[str, Any],
    control_rollout: Mapping[str, Any],
    candidate_rollout: Mapping[str, Any],
    *,
    coefficient: float = 0.125,
    tolerance: float = 5e-5,
) -> dict[str, Any]:
    control = _train_rows(control_train)
    candidate = _train_rows(candidate_train)
    control_credit, _ = _rollout_credit(control_rollout)
    candidate_credit, support = _rollout_credit(candidate_rollout)
    keys_match = set(control) == set(candidate) and bool(control)
    invariant_max_errors = {field: 0.0 for field in INVARIANT_FIELDS}
    task_advantage_max_error = 0.0
    advantage_offset_delta_max_error = 0.0
    rollout_offset_max_error = 0.0
    changed_offset_tokens = 0
    offset_delta_l1 = 0.0
    offset_delta_sum = 0.0
    errors = []
    if not keys_match:
        errors.append("train sample indices differ")
    for index in sorted(set(control) & set(candidate)):
        left = control[index]
        right = candidate[index]
        for field in INVARIANT_FIELDS:
            error = _max_error(left[field], right[field])
            if error is None:
                errors.append(f"sample {index} {field} lengths differ")
            else:
                invariant_max_errors[field] = max(
                    invariant_max_errors[field],
                    error,
                )
        vectors = (
            left["advantages"],
            right["advantages"],
            left["compactionrl_summary_token_credit_offsets"],
            right["compactionrl_summary_token_credit_offsets"],
        )
        if len({len(vector) for vector in vectors}) != 1:
            errors.append(f"sample {index} actor vectors differ in length")
            continue
        for control_adv, candidate_adv, control_offset, candidate_offset in zip(
            *vectors
        ):
            task_advantage_max_error = max(
                task_advantage_max_error,
                abs(
                    (control_adv - control_offset)
                    - (candidate_adv - candidate_offset)
                ),
            )
            advantage_offset_delta_max_error = max(
                advantage_offset_delta_max_error,
                abs(
                    (candidate_adv - control_adv)
                    - (candidate_offset - control_offset)
                ),
            )
            delta = candidate_offset - control_offset
            changed_offset_tokens += int(abs(delta) > tolerance)
            offset_delta_l1 += abs(delta)
            offset_delta_sum += delta
        if index in control_credit or index in candidate_credit:
            raw_left = control_credit.get(index, [0.0] * len(vectors[0]))
            raw_right = candidate_credit.get(index, [0.0] * len(vectors[0]))
            if not (len(raw_left) == len(raw_right) == len(vectors[0])):
                errors.append(f"sample {index} rollout credit lengths differ")
            else:
                for position, (raw_control, raw_candidate) in enumerate(
                    zip(raw_left, raw_right)
                ):
                    expected = coefficient * (raw_candidate - raw_control)
                    observed = vectors[3][position] - vectors[2][position]
                    rollout_offset_max_error = max(
                        rollout_offset_max_error,
                        abs(expected - observed),
                    )

    passed = (
        keys_match
        and not errors
        and all(error <= tolerance for error in invariant_max_errors.values())
        and task_advantage_max_error <= tolerance
        and advantage_offset_delta_max_error <= tolerance
        and rollout_offset_max_error <= tolerance
        and changed_offset_tokens > 0
        and support["selected_events"] > 0
    )
    return {
        "schema_version": 1,
        "passed": passed,
        "samples": len(control),
        "coefficient": coefficient,
        "invariant_max_errors": invariant_max_errors,
        "task_advantage_max_error": task_advantage_max_error,
        "advantage_offset_delta_max_error": advantage_offset_delta_max_error,
        "rollout_offset_max_error": rollout_offset_max_error,
        "changed_offset_tokens": changed_offset_tokens,
        "offset_delta_l1": offset_delta_l1,
        "offset_delta_sum": offset_delta_sum,
        "candidate_causal_support": support,
        "errors": errors[:50],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--control-train-dump", required=True)
    parser.add_argument("--candidate-train-dump", required=True)
    parser.add_argument("--control-rollout-dump", required=True)
    parser.add_argument("--candidate-rollout-dump", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--coefficient", type=float, default=0.125)
    args = parser.parse_args()
    report = audit(
        load_artifact(args.control_train_dump),
        load_artifact(args.candidate_train_dump),
        load_artifact(args.control_rollout_dump),
        load_artifact(args.candidate_rollout_dump),
        coefficient=args.coefficient,
    )
    output = Path(args.output)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
