#!/usr/bin/env python3
"""Decompose token-local actor credit and evaluate offline weight choices."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from scripts.audit_slime_e2e import _integer, _vector, load_artifact


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def analyze_rollout_data(
    rollout_data: Mapping[str, Any],
    *,
    current_coefficient: float = 0.25,
    coefficient_sweep: Sequence[float] = (0.05, 0.1, 0.125, 0.25),
) -> dict[str, Any]:
    """Reconstruct task advantage and summarize counterfactual credit scales."""

    required = (
        "advantages",
        "compactionrl_summary_token_credit_offsets",
        "loss_masks",
        "metadata",
        "sample_indices",
    )
    missing = [name for name in required if name not in rollout_data]
    if missing:
        raise ValueError(f"train dump is missing fields: {missing}")
    lengths = {name: len(rollout_data[name]) for name in required}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"train dump fields are misaligned: {lengths}")
    if not math.isfinite(current_coefficient) or current_coefficient <= 0:
        raise ValueError("current coefficient must be finite and positive")
    coefficients = [float(value) for value in coefficient_sweep]
    if any(not math.isfinite(value) or value < 0 for value in coefficients):
        raise ValueError("coefficient sweep must be finite and non-negative")

    task_abs = 0.0
    task_sum = 0.0
    auxiliary_abs = 0.0
    auxiliary_sum = 0.0
    combined_abs = 0.0
    policy_tokens = 0
    credited_tokens = 0
    task_nonzero_tokens = 0
    same_sign_tokens = 0
    opposite_sign_tokens = 0
    occurrence_counts = {"supported": 0, "repeated": 0, "unsupported": 0}
    occurrence_records_seen = 0
    positive_raw_mass = 0.0
    negative_raw_mass = 0.0
    summary_rows = []

    for position, (advantages_raw, offsets_raw, mask_raw, metadata, sample_index) in enumerate(
        zip(
            rollout_data["advantages"],
            rollout_data["compactionrl_summary_token_credit_offsets"],
            rollout_data["loss_masks"],
            rollout_data["metadata"],
            rollout_data["sample_indices"],
        )
    ):
        advantages = [float(value) for value in _vector(advantages_raw)]
        offsets = [float(value) for value in _vector(offsets_raw)]
        mask = [bool(value) for value in _vector(mask_raw)]
        if not (len(advantages) == len(offsets) == len(mask)):
            raise ValueError(f"sample position {position} has token misalignment")
        if not isinstance(metadata, Mapping):
            raise TypeError(f"sample position {position} metadata is not a mapping")
        index = _integer(sample_index)
        segment_order = index % 1000
        is_summary = segment_order % 2 == 1
        raw_credit = [offset / current_coefficient for offset in offsets]
        positive_raw_mass += sum(value for value in raw_credit if value > 0)
        negative_raw_mass += sum(-value for value in raw_credit if value < 0)
        segment_task_abs = 0.0
        segment_aux_abs = 0.0
        segment_aux_sum = 0.0
        segment_credited_tokens = 0
        for advantage, offset, enabled in zip(advantages, offsets, mask):
            if not enabled:
                if abs(offset) > 1e-12:
                    raise ValueError(
                        f"sample position {position} has credit outside actor mask"
                    )
                continue
            base = advantage - offset
            policy_tokens += 1
            task_abs += abs(base)
            task_sum += base
            auxiliary_abs += abs(offset)
            auxiliary_sum += offset
            combined_abs += abs(advantage)
            segment_task_abs += abs(base)
            segment_aux_abs += abs(offset)
            segment_aux_sum += offset
            if abs(base) > 1e-12:
                task_nonzero_tokens += 1
            if abs(offset) > 1e-12:
                credited_tokens += 1
                segment_credited_tokens += 1
                if base * offset > 0:
                    same_sign_tokens += 1
                elif base * offset < 0:
                    opposite_sign_tokens += 1

        records = metadata.get("compactionrl_summary_token_credit_records") or []
        segment_occurrences = {"supported": 0, "repeated": 0, "unsupported": 0}
        for record in records:
            kind = str(record.get("kind"))
            if kind not in occurrence_counts:
                raise ValueError(f"sample position {position} has unknown kind {kind!r}")
            occurrence_counts[kind] += 1
            occurrence_records_seen += 1
            segment_occurrences[kind] += 1
        if is_summary:
            if len(raw_credit) != len(mask):
                raise ValueError(f"summary position {position} raw credit is misaligned")
            summary_rows.append(
                {
                    "sample_index": index,
                    "policy_tokens": sum(mask),
                    "credited_tokens": segment_credited_tokens,
                    "task_advantage_abs_sum": segment_task_abs,
                    "auxiliary_abs_sum": segment_aux_abs,
                    "auxiliary_sum": segment_aux_sum,
                    "raw_credit_abs_sum": segment_aux_abs / current_coefficient,
                    "raw_credit_sum": segment_aux_sum / current_coefficient,
                    "occurrences": segment_occurrences,
                }
            )
        elif any(abs(value) > 1e-12 for value in offsets):
            raise ValueError(f"execution position {position} carries token credit")

    raw_abs = auxiliary_abs / current_coefficient
    raw_sum = auxiliary_sum / current_coefficient
    supported = occurrence_counts["supported"]
    negative_occurrences = (
        occurrence_counts["repeated"] + occurrence_counts["unsupported"]
    )
    neutral_supported_weight = (
        (
            negative_occurrences / supported
            if supported
            else negative_raw_mass / positive_raw_mass
            if positive_raw_mass
            else None
        )
    )
    counterfactuals = []
    for coefficient in coefficients:
        absolute_mass = coefficient * raw_abs
        counterfactuals.append(
            {
                "scheme": "current_occurrence_weights",
                "coefficient": coefficient,
                "auxiliary_abs_sum": absolute_mass,
                "auxiliary_to_task_abs_ratio": _safe_ratio(
                    absolute_mass, task_abs
                ),
                "net_auxiliary_sum": coefficient * raw_sum,
            }
        )
    for target_ratio in (0.025, 0.05):
        counterfactuals.append(
            {
                "scheme": "target_auxiliary_to_task_abs_ratio",
                "target_ratio": target_ratio,
                "suggested_coefficient": (
                    target_ratio * task_abs / raw_abs if raw_abs else None
                ),
            }
        )

    return {
        "schema_version": 1,
        "current_coefficient": current_coefficient,
        "policy_tokens": policy_tokens,
        "summary_segments": len(summary_rows),
        "credited_tokens": credited_tokens,
        "credited_policy_token_fraction": _safe_ratio(
            credited_tokens, policy_tokens
        ),
        "task_advantage": {
            "sum": task_sum,
            "abs_sum": task_abs,
            "nonzero_tokens": task_nonzero_tokens,
        },
        "auxiliary": {
            "sum": auxiliary_sum,
            "abs_sum": auxiliary_abs,
            "raw_sum": raw_sum,
            "raw_abs_sum": raw_abs,
            "to_task_abs_ratio": _safe_ratio(auxiliary_abs, task_abs),
            "same_sign_task_tokens": same_sign_tokens,
            "opposite_sign_task_tokens": opposite_sign_tokens,
        },
        "combined_advantage_abs_sum": combined_abs,
        "occurrence_records": {
            "available": occurrence_records_seen > 0,
            "counts": occurrence_counts,
        },
        "occurrence_mass_equivalents": {
            "supported": positive_raw_mass,
            "negative": negative_raw_mass,
            "note": (
                "Every occurrence has unit raw mass, so these equal occurrence "
                "counts up to floating-point error even when train metadata "
                "does not retain repeated-versus-unsupported records."
            ),
        },
        "occurrence_balance": {
            "supported_minus_negative": positive_raw_mass - negative_raw_mass,
            "neutral_supported_weight": neutral_supported_weight,
        },
        "summary_distribution": {
            "segments_with_positive_net_credit": sum(
                row["raw_credit_sum"] > 1e-12 for row in summary_rows
            ),
            "segments_with_negative_net_credit": sum(
                row["raw_credit_sum"] < -1e-12 for row in summary_rows
            ),
            "segments_with_zero_net_credit": sum(
                abs(row["raw_credit_sum"]) <= 1e-12 for row in summary_rows
            ),
            "mean_policy_tokens": (
                sum(row["policy_tokens"] for row in summary_rows)
                / len(summary_rows)
                if summary_rows
                else None
            ),
            "mean_credited_tokens": (
                sum(row["credited_tokens"] for row in summary_rows)
                / len(summary_rows)
                if summary_rows
                else None
            ),
        },
        "counterfactuals": counterfactuals,
        "interpretation_boundary": (
            "This is an exact decomposition of saved token advantages, not a "
            "counterfactual parameter update or behavioral prediction."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dump", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--current-coefficient", type=float, default=0.25)
    args = parser.parse_args()
    artifact = load_artifact(args.train_dump)
    payload = analyze_rollout_data(
        artifact.get("rollout_data") or {},
        current_coefficient=args.current_coefficient,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
