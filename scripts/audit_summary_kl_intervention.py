#!/usr/bin/env python3
"""Audit the strict tensor boundary of summary-only reference KL.

The compared update must precede the first differing actor optimizer step in
two deterministic runs. Every rollout and standard PPO/value tensor must be
identical. The candidate may add only a summary-segment KL numerator mask while
retaining the original full actor-token denominator.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from compactionrl.adapters.slime import SEGMENT_INDEX_STRIDE
from scripts.audit_slime_e2e import _integer, _vector, load_artifact
from scripts.compare_rollout_streams import logical_task_rows_from_artifact


STANDARD_FIELDS = (
    "rollout_ids",
    "sample_indices",
    "raw_reward",
    "rewards",
    "values",
    "returns",
    "advantages",
    "loss_masks",
    "rollout_mask_sums",
)


def _close(left: Sequence[float], right: Sequence[float], tolerance: float) -> bool:
    return len(left) == len(right) and all(
        abs(a - b) <= tolerance for a, b in zip(left, right)
    )


def _rows(
    artifact: Mapping[str, Any],
    *,
    require_kl_mask: bool,
) -> tuple[dict[tuple[int, int], dict[str, list[float]]], Mapping[str, Any]]:
    rollout_data = artifact.get("rollout_data") or {}
    required = set(STANDARD_FIELDS)
    if require_kl_mask:
        required.add("compactionrl_kl_loss_masks")
    missing = sorted(required - set(rollout_data))
    if missing:
        raise ValueError(f"train dump is missing fields: {missing}")
    lengths = {field: len(rollout_data[field]) for field in required}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"train dump fields are misaligned: {lengths}")

    rows = {}
    for position, (rollout_id, sample_index) in enumerate(
        zip(
            rollout_data["rollout_ids"],
            rollout_data["sample_indices"],
            strict=True,
        )
    ):
        key = (_integer(rollout_id), _integer(sample_index))
        if key in rows:
            raise ValueError(f"duplicate train sample key: {key}")
        rows[key] = {
            field: _vector(rollout_data[field][position])
            for field in required
            if field not in {"rollout_ids", "sample_indices"}
        }
    return rows, rollout_data


def audit_summary_kl_intervention(
    control_rollout: Mapping[str, Any],
    candidate_rollout: Mapping[str, Any],
    control_train: Mapping[str, Any],
    candidate_train: Mapping[str, Any],
    *,
    tolerance: float = 5e-5,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: Any) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    control_trajectories = logical_task_rows_from_artifact(
        dict(control_rollout), source="control rollout"
    )
    candidate_trajectories = logical_task_rows_from_artifact(
        dict(candidate_rollout), source="candidate rollout"
    )
    check(
        "rollout_trajectories_identical_before_kl_intervention",
        bool(control_trajectories)
        and control_trajectories == candidate_trajectories,
        {"logical_rollouts": len(control_trajectories)},
    )

    control, control_data = _rows(control_train, require_kl_mask=False)
    candidate, _ = _rows(candidate_train, require_kl_mask=True)
    keys_match = bool(control) and set(control) == set(candidate)
    check(
        "train_sample_keys_identical",
        keys_match,
        {"control_samples": len(control), "candidate_samples": len(candidate)},
    )

    standard_comparison_fields = (
        "raw_reward",
        "rewards",
        "values",
        "returns",
        "advantages",
        "loss_masks",
        "rollout_mask_sums",
    )
    field_errors: dict[str, list[tuple[int, int]]] = {
        field: [] for field in standard_comparison_fields
    }
    if keys_match:
        for key in sorted(control):
            for field in standard_comparison_fields:
                if not _close(control[key][field], candidate[key][field], tolerance):
                    field_errors[field].append(key)
    for field in standard_comparison_fields:
        check(
            f"{field}_identical",
            keys_match and not field_errors[field],
            {"mismatched_sample_keys": field_errors[field][:20]},
        )

    mask_errors = []
    denominator_errors = []
    summary_segments = 0
    execution_segments = 0
    summary_tokens = 0
    actor_tokens = 0
    if keys_match:
        group_actor_totals: dict[int, int] = {}
        for rollout_id, _sample_index in candidate:
            group_actor_totals.setdefault(rollout_id, 0)
        for (rollout_id, _sample_index), row in candidate.items():
            group_actor_totals[rollout_id] += sum(
                int(value) for value in row["loss_masks"]
            )

        for key, row in sorted(candidate.items()):
            rollout_id, sample_index = key
            actor_mask = [int(value) for value in row["loss_masks"]]
            kl_mask = [
                int(value) for value in row["compactionrl_kl_loss_masks"]
            ]
            is_summary = (sample_index % SEGMENT_INDEX_STRIDE) % 2 == 1
            expected = actor_mask if is_summary else [0] * len(actor_mask)
            if kl_mask != expected:
                mask_errors.append(key)
            summary_segments += int(is_summary)
            execution_segments += int(not is_summary)
            summary_tokens += sum(kl_mask)
            actor_tokens += sum(actor_mask)
            denoms = row["rollout_mask_sums"]
            if len(denoms) != 1 or abs(
                denoms[0] - group_actor_totals[rollout_id]
            ) > tolerance:
                denominator_errors.append(key)

    check(
        "candidate_kl_mask_is_summary_only",
        summary_segments > 0
        and execution_segments > 0
        and summary_tokens > 0
        and not mask_errors,
        {
            "summary_segments": summary_segments,
            "execution_segments": execution_segments,
            "summary_tokens": summary_tokens,
            "mismatched_sample_keys": mask_errors[:20],
        },
    )
    check(
        "candidate_kl_uses_original_actor_denominator",
        actor_tokens >= summary_tokens > 0 and not denominator_errors,
        {
            "summary_tokens": summary_tokens,
            "actor_tokens": actor_tokens,
            "summary_token_fraction": (
                summary_tokens / actor_tokens if actor_tokens else None
            ),
            "mismatched_sample_keys": denominator_errors[:20],
        },
    )
    check(
        "control_has_no_summary_only_kl_mask",
        "compactionrl_kl_loss_masks" not in control_data,
        {"control_fields": sorted(control_data)},
    )

    failed = [item["name"] for item in checks if not item["passed"]]
    return {
        "schema_version": 1,
        "audit_kind": "summary_only_reference_kl_intervention",
        "passed": not failed,
        "tolerance": tolerance,
        "failed_checks": failed,
        "checks": checks,
        "summary": {
            "logical_rollouts": len(candidate_trajectories),
            "train_samples": len(candidate),
            "summary_segments": summary_segments,
            "execution_segments": execution_segments,
            "summary_kl_tokens": summary_tokens,
            "actor_denominator_tokens": actor_tokens,
            "summary_kl_token_fraction": (
                summary_tokens / actor_tokens if actor_tokens else None
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--control-rollout-dump", required=True)
    parser.add_argument("--candidate-rollout-dump", required=True)
    parser.add_argument("--control-train-dump", required=True)
    parser.add_argument("--candidate-train-dump", required=True)
    parser.add_argument("--tolerance", type=float, default=5e-5)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    payload = audit_summary_kl_intervention(
        load_artifact(args.control_rollout_dump),
        load_artifact(args.candidate_rollout_dump),
        load_artifact(args.control_train_dump),
        load_artifact(args.candidate_train_dump),
        tolerance=args.tolerance,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    raise SystemExit(0 if payload["passed"] else 1)


if __name__ == "__main__":
    main()
