#!/usr/bin/env python3
"""Join exact token-credit audit rows to saved actor advantages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

from scripts.audit_slime_e2e import _integer, _vector, load_artifact


def analyze(
    train: Mapping[str, Any],
    audit: Mapping[str, Any],
    *,
    coefficient: float = 0.125,
) -> dict[str, Any]:
    rollout_data = train.get("rollout_data")
    schema_path = "rollout_data" if isinstance(rollout_data, Mapping) else "root"
    if not isinstance(rollout_data, Mapping):
        rollout_data = train
    indices = [_integer(value) for value in rollout_data["sample_indices"]]
    positions_by_index = {index: position for position, index in enumerate(indices)}
    if len(positions_by_index) != len(indices):
        raise ValueError("train dump has duplicate sample indices")

    selected = [
        row
        for row in audit["phase17_counterfactual"]["rows"]
        if row.get("structural_prefix")
    ]
    prefix_task_abs = 0.0
    prefix_old_aux_abs = 0.0
    prefix_new_aux_abs = 0.0
    occurrence_old_aux_abs = 0.0
    occurrence_new_aux_abs = 0.0
    event_rows = []
    for row in selected:
        sample_index = int(row["sample_index"])
        if sample_index not in positions_by_index:
            raise ValueError(f"audit sample {sample_index} is absent from train dump")
        position = positions_by_index[sample_index]
        advantages = [
            float(value) for value in _vector(rollout_data["advantages"][position])
        ]
        offsets = [
            float(value)
            for value in _vector(
                rollout_data["compactionrl_summary_token_credit_offsets"][position]
            )
        ]
        mask = [
            bool(value) for value in _vector(rollout_data["loss_masks"][position])
        ]
        if not (len(advantages) == len(offsets) == len(mask)):
            raise ValueError(f"sample {sample_index} has token-vector misalignment")
        prefix = [int(value) for value in row["causal_prefix_token_positions"]]
        occurrence = [int(value) for value in row["occurrence_token_positions"]]
        if not prefix or not occurrence:
            raise ValueError(f"selected sample {sample_index} has empty support")
        if any(not mask[token] for token in [*prefix, *occurrence]):
            raise ValueError(f"selected sample {sample_index} leaves actor mask")

        task = [advantage - offset for advantage, offset in zip(advantages, offsets)]
        event_prefix_task_abs = sum(abs(task[token]) for token in prefix)
        event_prefix_old_aux_abs = sum(abs(offsets[token]) for token in prefix)
        event_occurrence_old_aux_abs = sum(
            abs(offsets[token]) for token in occurrence
        )
        expected_old = coefficient
        if abs(event_prefix_old_aux_abs) > 1e-8:
            raise ValueError(
                f"sample {sample_index} prefix already carries auxiliary credit"
            )
        if abs(event_occurrence_old_aux_abs - expected_old) > 1e-6:
            raise ValueError(
                f"sample {sample_index} occurrence mass "
                f"{event_occurrence_old_aux_abs} != {expected_old}"
            )
        event_prefix_new_aux_abs = coefficient * 0.75
        event_occurrence_new_aux_abs = coefficient * 0.25
        prefix_task_abs += event_prefix_task_abs
        prefix_old_aux_abs += event_prefix_old_aux_abs
        prefix_new_aux_abs += event_prefix_new_aux_abs
        occurrence_old_aux_abs += event_occurrence_old_aux_abs
        occurrence_new_aux_abs += event_occurrence_new_aux_abs
        event_rows.append(
            {
                "sample_index": sample_index,
                "kind": row["kind"],
                "prefix_tokens": len(prefix),
                "occurrence_tokens": len(occurrence),
                "prefix_task_advantage_abs_sum": event_prefix_task_abs,
                "prefix_new_auxiliary_abs_sum": event_prefix_new_aux_abs,
                "occurrence_old_auxiliary_abs_sum": event_occurrence_old_aux_abs,
                "occurrence_new_auxiliary_abs_sum": event_occurrence_new_aux_abs,
            }
        )

    relocated = prefix_new_aux_abs
    removed_from_occurrence = occurrence_old_aux_abs - occurrence_new_aux_abs
    return {
        "schema_version": 1,
        "train_payload_schema_path": schema_path,
        "passed": (
            bool(selected)
            and abs(relocated - removed_from_occurrence) <= 1e-8
            and prefix_old_aux_abs <= 1e-8
        ),
        "coefficient": coefficient,
        "selected_events": len(selected),
        "selected_prefix_tokens": sum(row["prefix_tokens"] for row in event_rows),
        "prefix_task_advantage_abs_sum": prefix_task_abs,
        "prefix_old_auxiliary_abs_sum": prefix_old_aux_abs,
        "prefix_new_auxiliary_abs_sum": prefix_new_aux_abs,
        "prefix_auxiliary_to_local_task_abs_ratio": (
            prefix_new_aux_abs / prefix_task_abs if prefix_task_abs else None
        ),
        "occurrence_old_auxiliary_abs_sum": occurrence_old_aux_abs,
        "occurrence_new_auxiliary_abs_sum": occurrence_new_aux_abs,
        "removed_from_occurrence_abs_sum": removed_from_occurrence,
        "mass_relocation_error": relocated - removed_from_occurrence,
        "events": event_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dump", required=True)
    parser.add_argument("--audit", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--coefficient", type=float, default=0.125)
    args = parser.parse_args()
    report = analyze(
        load_artifact(args.train_dump),
        json.loads(Path(args.audit).read_text(encoding="utf-8")),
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
