#!/usr/bin/env python3
"""Audit token-local credit directly from a saved rollout batch."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping

from scripts.audit_slime_e2e import _to_builtin, load_artifact


def audit_payload(
    payload: Mapping[str, Any],
    tolerance: float = 1e-6,
    tokenizer: Any | None = None,
) -> dict:
    errors = []
    summary_segments = 0
    execution_segments = 0
    occurrence_counts = {
        "supported": 0,
        "repeated": 0,
        "unsupported": 0,
        "post_coverage_tail": 0,
    }
    positive_tokens = 0
    negative_tokens = 0
    absolute_raw_mass = 0.0
    full_coverage_summaries = 0
    historical_tail_eligible_tokens = 0
    bounded_phase16_tail_tokens = 0
    phase17_negative_events = 0
    phase17_gap_eligible_events = 0
    phase17_prefix_eligible_events = 0
    phase17_prefix_tokens = 0
    phase17_structural_prefix_events = 0
    phase17_live_schema_events = 0
    phase17_rows = []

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
        plan_records = [
            record
            for record in records
            if record.get("kind") in {"supported", "repeated", "unsupported"}
        ]
        previous_occurrence_end = -1
        sample_tokens = [
            int(token)
            for token in _to_builtin(sample.get("tokens", []))
        ]
        response_tokens = (
            sample_tokens[-response_length:]
            if response_length >= 0 and len(sample_tokens) >= response_length
            else []
        )
        for record in plan_records:
            credited_positions = sorted(
                int(position) for position in record.get("token_positions", [])
            )
            if not credited_positions:
                continue
            has_explicit_prefix_schema = (
                "occurrence_token_positions" in record
                and "causal_prefix_token_positions" in record
            )
            occurrence_positions = sorted(
                int(position)
                for position in (
                    record.get("occurrence_token_positions", [])
                    if has_explicit_prefix_schema
                    else credited_positions
                )
            )
            recorded_prefix_positions = sorted(
                int(position)
                for position in record.get("causal_prefix_token_positions", [])
            )
            if not occurrence_positions:
                errors.append(
                    f"summary sample {sample_index} has empty occurrence support"
                )
                continue
            kind = str(record.get("kind"))
            if kind in {"repeated", "unsupported"}:
                phase17_negative_events += 1
                phase17_live_schema_events += int(has_explicit_prefix_schema)
                if has_explicit_prefix_schema and recorded_prefix_positions:
                    # Phase-17 live artifacts already include the relocated support.
                    # Do not apply the Phase-16 counterfactual selector a second time.
                    prefix_positions = recorded_prefix_positions
                else:
                    prefix_positions = [
                        position
                        for position in range(
                            previous_occurrence_end + 1,
                            occurrence_positions[0],
                        )
                        if (
                            position not in covered
                            and abs(raw_credit[position]) <= tolerance
                        )
                    ][-8:]
                if prefix_positions:
                    phase17_gap_eligible_events += 1
                prefix_token_ids = (
                    [response_tokens[position] for position in prefix_positions]
                    if response_tokens
                    else []
                )
                prefix_text = (
                    tokenizer.decode(
                        prefix_token_ids,
                        skip_special_tokens=False,
                        clean_up_tokenization_spaces=False,
                    )
                    if tokenizer is not None and prefix_token_ids
                    else None
                )
                recorded_marker = record.get("causal_prefix_structural_marker")
                structural = (
                    bool(recorded_marker)
                    if has_explicit_prefix_schema
                    else bool(
                        prefix_text
                        and any(
                            marker in prefix_text.upper()
                            for marker in (
                                "MILESTONES",
                                "MILESTONE",
                                "ORDERED PLAN",
                                "PLAN:",
                            )
                        )
                    )
                )
                phase17_structural_prefix_events += int(structural)
                selected_prefix_positions = prefix_positions if structural else []
                applied_prefix_fraction = (
                    float(record.get("negative_event_prefix_fraction", 0.0))
                    if has_explicit_prefix_schema
                    else (0.75 if structural else 0.0)
                )
                if structural and applied_prefix_fraction <= 0.0:
                    errors.append(
                        f"summary sample {sample_index} structural prefix has "
                        "no applied mass fraction"
                    )
                if not structural and applied_prefix_fraction != 0.0:
                    errors.append(
                        f"summary sample {sample_index} non-structural prefix "
                        "has applied mass"
                    )
                if has_explicit_prefix_schema:
                    if bool(recorded_prefix_positions) != structural:
                        errors.append(
                            f"summary sample {sample_index} recorded prefix "
                            "support and structural marker disagree"
                        )
                    observed_prefix_mass = sum(
                        raw_credit[position]
                        for position in recorded_prefix_positions
                    )
                    observed_occurrence_mass = sum(
                        raw_credit[position] for position in occurrence_positions
                    )
                    if (
                        abs(observed_prefix_mass + applied_prefix_fraction)
                        > tolerance
                    ):
                        errors.append(
                            f"summary sample {sample_index} prefix mass "
                            f"{observed_prefix_mass:.6g} != "
                            f"{-applied_prefix_fraction:.6g}"
                        )
                    if (
                        abs(
                            observed_occurrence_mass
                            + (1.0 - applied_prefix_fraction)
                        )
                        > tolerance
                    ):
                        errors.append(
                            f"summary sample {sample_index} occurrence-only mass "
                            f"{observed_occurrence_mass:.6g} != "
                            f"{-(1.0 - applied_prefix_fraction):.6g}"
                        )
                if selected_prefix_positions:
                    phase17_prefix_eligible_events += 1
                    phase17_prefix_tokens += len(selected_prefix_positions)
                phase17_rows.append(
                    {
                        "sample_index": sample_index,
                        "kind": kind,
                        "token": record.get("token"),
                        "occurrence_token_positions": occurrence_positions,
                        "candidate_prefix_token_positions": prefix_positions,
                        "candidate_prefix_token_ids": prefix_token_ids,
                        "causal_prefix_token_positions": selected_prefix_positions,
                        "causal_prefix_text": prefix_text,
                        "structural_prefix": structural,
                        "prefix_raw_mass": -applied_prefix_fraction,
                        "occurrence_raw_mass": -(1.0 - applied_prefix_fraction),
                        "event_raw_mass": -1.0,
                    }
                )
            previous_occurrence_end = max(
                previous_occurrence_end,
                max(occurrence_positions),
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
        fidelity = metadata.get("compactionrl_summary_fidelity") or {}
        expected_tokens = {
            str(token) for token in fidelity.get("expected_tokens", [])
        }
        supported_records = [
            record for record in records if record.get("kind") == "supported"
        ]
        supported_tokens = {
            str(record.get("token")) for record in supported_records
        }
        if expected_tokens and supported_tokens == expected_tokens:
            supported_positions = [
                int(position)
                for record in supported_records
                for position in record.get("token_positions", [])
            ]
            if supported_positions:
                full_coverage_summaries += 1
                coverage_end_position = max(supported_positions)
                eligible = [
                    position
                    for position, value in enumerate(raw_credit)
                    if position > coverage_end_position
                    and position not in covered
                    and abs(value) <= tolerance
                ]
                historical_tail_eligible_tokens += len(eligible)
                bounded_phase16_tail_tokens += min(25, len(eligible))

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
        "phase16_counterfactual": {
            "full_coverage_summaries": full_coverage_summaries,
            "historical_tail_eligible_tokens": historical_tail_eligible_tokens,
            "bounded_tail_tokens_at_25_per_summary": bounded_phase16_tail_tokens,
            "raw_tail_mass_at_minus_0_02": (
                -0.02 * bounded_phase16_tail_tokens
            ),
            "scaled_tail_mass_at_coefficient_0_125": (
                -0.0025 * bounded_phase16_tail_tokens
            ),
        },
        "phase17_counterfactual": {
            "analysis_mode": (
                "live_recorded_support"
                if phase17_live_schema_events == phase17_negative_events
                and phase17_negative_events
                else (
                    "phase16_counterfactual"
                    if phase17_live_schema_events == 0
                    else "mixed_recorded_and_counterfactual"
                )
            ),
            "negative_events": phase17_negative_events,
            "gap_eligible_events": phase17_gap_eligible_events,
            "prefix_eligible_events": phase17_prefix_eligible_events,
            "prefix_eligible_event_fraction": (
                phase17_prefix_eligible_events / phase17_negative_events
                if phase17_negative_events
                else None
            ),
            "causal_prefix_tokens": phase17_prefix_tokens,
            "structural_prefix_events": phase17_structural_prefix_events,
            "structural_prefix_event_fraction": (
                phase17_structural_prefix_events / phase17_gap_eligible_events
                if phase17_gap_eligible_events
                else None
            ),
            "prefix_raw_mass": sum(
                float(row["prefix_raw_mass"]) for row in phase17_rows
            ),
            "occurrence_raw_mass_after_redistribution": (
                sum(float(row["occurrence_raw_mass"]) for row in phase17_rows)
            ),
            "total_negative_event_raw_mass": -float(phase17_negative_events),
            "rows": phase17_rows,
        },
        "errors": errors[:50],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout-dump", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tokenizer-path")
    args = parser.parse_args()
    tokenizer = None
    if args.tokenizer_path:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            args.tokenizer_path,
            local_files_only=True,
        )
    report = audit_payload(load_artifact(args.rollout_dump), tokenizer=tokenizer)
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
