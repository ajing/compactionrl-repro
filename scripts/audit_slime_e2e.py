#!/usr/bin/env python3
"""Audit a live slime CompactionRL update from saved rollout/train artifacts.

The auditor deliberately recomputes cross-trajectory GAE with the
framework-neutral implementation instead of calling the slime hook again.
It accepts slime ``torch.save`` files in the official image and plain JSON in
unit tests or exported result bundles.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import glob
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from compactionrl.advantages import (
    SegmentSignals,
    cross_trajectory_gae,
    stitched_trajectory_gae,
)
from compactionrl.adapters.slime import (
    SEGMENT_INDEX_STRIDE,
    build_summary_fidelity_auxiliary_offsets,
    build_summary_token_credit_offsets,
)
from integrations.slime.rollout import deterministic_sampling_seed


def _to_builtin(value: Any) -> Any:
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        tensor = value.detach().cpu()
        if tensor.numel() == 1:
            return tensor.item()
        return tensor.reshape(-1).tolist()
    if isinstance(value, Mapping):
        return {str(key): _to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(item) for item in value]
    return value


def load_artifact(path: str | Path) -> Any:
    path = Path(path)
    if path.suffix == ".json":
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    if path.suffix != ".pt":
        raise ValueError(f"unsupported artifact extension: {path}")
    import torch

    return _to_builtin(torch.load(path, map_location="cpu", weights_only=False))


def _vector(value: Any) -> list[float]:
    value = _to_builtin(value)
    if not isinstance(value, list):
        value = [value]
    result: list[float] = []
    for item in value:
        if isinstance(item, list):
            result.extend(_vector(item))
        else:
            result.append(float(item))
    return result


def _integer(value: Any) -> int:
    value = _to_builtin(value)
    if isinstance(value, list):
        if len(value) != 1:
            raise ValueError(f"expected scalar integer, got {value!r}")
        value = value[0]
    return int(value)


def _kind(sample_or_metadata: Mapping[str, Any]) -> str:
    metadata = sample_or_metadata.get("metadata") or sample_or_metadata.get("train_metadata") or {}
    return str(metadata.get("compactionrl_segment_kind", "unknown"))


def _group_positions(rollout_ids: Sequence[Any], sample_indices: Sequence[Any]) -> list[list[int]]:
    grouped: dict[int, list[int]] = defaultdict(list)
    for position, rollout_id in enumerate(rollout_ids):
        grouped[_integer(rollout_id)].append(position)
    return [
        sorted(positions, key=lambda position: _integer(sample_indices[position]))
        for positions in grouped.values()
    ]


def _check(checks: list[dict[str, Any]], name: str, passed: bool, detail: Any) -> None:
    checks.append({"name": name, "passed": bool(passed), "detail": _to_builtin(detail)})


def _finite_nonzero(values: Iterable[float]) -> bool:
    values = list(values)
    return bool(values) and all(math.isfinite(value) for value in values) and any(value > 0 for value in values)


def critic_update_metrics(log_text: str) -> list[dict[str, float]]:
    """Extract one value-loss/grad-norm record per completed critic step."""

    pattern = re.compile(
        r"train/critic-value_loss': ([0-9.eE+-]+).*?"
        r"train/critic-grad_norm': ([0-9.eE+-]+)"
    )
    return [
        {"value_loss": float(value_loss), "grad_norm": float(grad_norm)}
        for value_loss, grad_norm in pattern.findall(log_text)
    ]


def deterministic_training_marker_count(log_text: str) -> int:
    """Count independent Megatron role initializations in deterministic mode."""

    return log_text.count("> running in deterministic mode")


def audit_payloads(
    rollout_dump: Mapping[str, Any],
    train_dump: Mapping[str, Any],
    *,
    grad_norms: Mapping[str, float],
    checkpoint_files: Sequence[str],
    gamma: float = 1.0,
    alpha: float = 1.5,
    kl_coefficient: float = 0.0,
    tolerance: float = 5e-5,
    train_summaries: bool = True,
    value_target_mode: str = "reported_local",
    correction_mode: str = "source_lambda",
    deterministic_sampling: bool = False,
    expect_actor_skipped: bool = False,
    actor_positive_reward_advantages_only: bool = False,
    actor_reward_threshold: float = 0.0,
    summary_only_kl_loss: bool = False,
    summary_fidelity_auxiliary_coefficient: float = 0.0,
    summary_token_credit_coefficient: float = 0.0,
) -> dict[str, Any]:
    if value_target_mode not in {"reported_local", "stitched_bootstrap"}:
        raise ValueError("unknown value_target_mode")
    actor_reward_threshold = float(actor_reward_threshold)
    if not math.isfinite(actor_reward_threshold):
        raise ValueError("actor_reward_threshold must be finite")
    summary_fidelity_auxiliary_coefficient = float(
        summary_fidelity_auxiliary_coefficient
    )
    if (
        not math.isfinite(summary_fidelity_auxiliary_coefficient)
        or summary_fidelity_auxiliary_coefficient < 0
    ):
        raise ValueError(
            "summary_fidelity_auxiliary_coefficient must be finite and non-negative"
        )
    summary_token_credit_coefficient = float(summary_token_credit_coefficient)
    if (
        not math.isfinite(summary_token_credit_coefficient)
        or summary_token_credit_coefficient < 0
    ):
        raise ValueError(
            "summary_token_credit_coefficient must be finite and non-negative"
        )
    if (
        summary_fidelity_auxiliary_coefficient > 0
        and summary_token_credit_coefficient > 0
    ):
        raise ValueError("summary auxiliary modes are mutually exclusive")
    checks: list[dict[str, Any]] = []
    trainable_samples = [
        sample
        for sample in rollout_dump.get("samples", [])
        if sample.get("status") in {"completed", "truncated"}
        and int(sample.get("response_length", 0)) > 0
    ]
    completed_samples = [
        sample for sample in trainable_samples if sample.get("status") == "completed"
    ]
    _check(
        checks,
        "completed_rollout_samples_present",
        bool(completed_samples),
        {"count": len(completed_samples)},
    )

    rollout_groups: list[list[Mapping[str, Any]]] = []
    if trainable_samples:
        grouped_samples: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
        for sample in trainable_samples:
            grouped_samples[_integer(sample["rollout_id"])].append(sample)
        rollout_groups = [
            sorted(group, key=lambda sample: _integer(sample["index"]))
            for group in grouped_samples.values()
        ]

    compact_groups = []
    for group in rollout_groups:
        kinds = [_kind(sample) for sample in group]
        metadata = [sample.get("metadata") or {} for sample in group]
        if "summary" in kinds or (
            not train_summaries
            and any(int(item.get("compactionrl_compactions_used", 0)) > 0 for item in metadata)
        ):
            compact_groups.append(group)
    _check(
        checks,
        "live_compaction_observed",
        bool(compact_groups),
        {"compact_groups": len(compact_groups), "total_groups": len(rollout_groups)},
    )

    group_contract_errors: list[str] = []
    summary_masks: list[list[int]] = []
    execution_masks: list[list[int]] = []
    complete_compaction_paths = 0
    prior_summary_markers = 0
    for group in compact_groups:
        rollout_id = _integer(group[0]["rollout_id"])
        rewards = {float(sample["reward"]) for sample in group}
        indices = [_integer(sample["index"]) for sample in group]
        kinds = [_kind(sample) for sample in group]
        if len(rewards) != 1:
            group_contract_errors.append(f"rollout {rollout_id}: sibling rewards differ")
        if len(set(indices)) != len(indices) or indices != sorted(indices):
            group_contract_errors.append(f"rollout {rollout_id}: indices are not unique and ordered")
        if kinds[0] == "execution" and any(
            kinds[index] == "summary" and "execution" in kinds[index + 1 :]
            for index in range(len(kinds))
        ):
            complete_compaction_paths += 1
        elif kinds and all(kind == "execution" for kind in kinds) and any(
            bool((sample.get("metadata") or {}).get("compactionrl_prior_summary_sampled"))
            for sample in group
        ):
            complete_compaction_paths += 1
        for sample in group:
            prior_summary_markers += int(
                bool((sample.get("metadata") or {}).get("compactionrl_prior_summary_sampled"))
            )
            mask = [int(value) for value in sample.get("loss_mask") or []]
            response_length = int(sample.get("response_length", 0))
            log_probs = sample.get("rollout_log_probs") or []
            clean_masked_summary = (
                not train_summaries
                and _kind(sample) == "summary"
                and bool(mask)
                and sum(mask) == 0
            )
            if (
                len(mask) != response_length
                or len(log_probs) != response_length
                or (sum(mask) <= 0 and not clean_masked_summary)
            ):
                group_contract_errors.append(
                    f"rollout {rollout_id}, sample {sample.get('index')}: response arrays misaligned"
                )
            if _kind(sample) == "summary":
                summary_masks.append(mask)
            elif _kind(sample) == "execution":
                execution_masks.append(mask)
    _check(checks, "compact_sibling_contract", not group_contract_errors, group_contract_errors)
    _check(
        checks,
        "execution_summary_execution_path_observed",
        complete_compaction_paths > 0,
        {"complete_compaction_paths": complete_compaction_paths},
    )
    if train_summaries:
        _check(
            checks,
            "summary_sampled_tokens_trainable",
            bool(summary_masks) and all(mask and all(value == 1 for value in mask) for mask in summary_masks),
            {"summary_segments": len(summary_masks)},
        )
    else:
        _check(
            checks,
            "summary_sampled_but_excluded_from_actor_loss",
            bool(summary_masks)
            and all(mask and sum(mask) == 0 for mask in summary_masks)
            and prior_summary_markers > 0,
            {
                "summary_actor_masked_segments": len(summary_masks),
                "prior_summary_execution_markers": prior_summary_markers,
            },
        )
    _check(
        checks,
        "execution_observations_masked",
        bool(execution_masks)
        and all(any(value == 1 for value in mask) and any(value == 0 for value in mask) for mask in execution_masks),
        {"execution_segments": len(execution_masks)},
    )

    if deterministic_sampling:
        seed_errors: list[str] = []
        seed_records = 0
        request_identities: set[tuple[int, str, int]] = set()
        derived_seeds: set[int] = set()
        for sample in trainable_samples:
            metadata = sample.get("metadata") or {}
            rollout_id = _integer(sample["rollout_id"])
            task_id = str(metadata.get("task_id", "missing-task-id"))
            if metadata.get("compactionrl_deterministic_sampling") is not True:
                seed_errors.append(
                    f"rollout {rollout_id}, sample {sample.get('index')}: deterministic marker missing"
                )
            raw_base_seed = metadata.get("compactionrl_sampling_seed_base")
            try:
                base_seed = int(raw_base_seed)
            except (TypeError, ValueError):
                seed_errors.append(
                    f"rollout {rollout_id}, sample {sample.get('index')}: invalid base seed"
                )
                continue
            records = metadata.get("compactionrl_sampling_seeds") or []
            if not records:
                seed_errors.append(
                    f"rollout {rollout_id}, sample {sample.get('index')}: no request seeds"
                )
                continue
            for record in records:
                try:
                    record_base = int(record["base_seed"])
                    generation_kind = str(record["generation_kind"])
                    generation_index = int(record["generation_index"])
                    observed_seed = int(record["seed"])
                except (KeyError, TypeError, ValueError):
                    seed_errors.append(
                        f"rollout {rollout_id}, sample {sample.get('index')}: malformed seed record"
                    )
                    continue
                expected_seed = deterministic_sampling_seed(
                    base_seed=base_seed,
                    rollout_id=rollout_id,
                    task_id=task_id,
                    generation_kind=generation_kind,
                    generation_index=generation_index,
                )
                identity = (rollout_id, generation_kind, generation_index)
                if identity in request_identities:
                    seed_errors.append(f"duplicate request seed identity: {identity}")
                request_identities.add(identity)
                if record_base != base_seed or observed_seed != expected_seed:
                    seed_errors.append(
                        f"request {identity}: observed seed {observed_seed}, expected {expected_seed}"
                    )
                derived_seeds.add(observed_seed)
                seed_records += 1
        _check(
            checks,
            "deterministic_request_sampling_seed_contract",
            seed_records > 0
            and len(derived_seeds) == seed_records
            and not seed_errors,
            {
                "request_seed_records": seed_records,
                "unique_derived_seeds": len(derived_seeds),
                "errors": seed_errors[:20],
            },
        )

    rollout_data = train_dump.get("rollout_data") or {}
    required = {
        "advantages",
        "returns",
        "values",
        "kl",
        "loss_masks",
        "rewards",
        "rollout_ids",
        "sample_indices",
    }
    if actor_positive_reward_advantages_only:
        required.add("raw_reward")
    if summary_only_kl_loss:
        required.update({"compactionrl_kl_loss_masks", "rollout_mask_sums"})
    if summary_fidelity_auxiliary_coefficient > 0:
        required.update(
            {
                "metadata",
                "compactionrl_summary_auxiliary_offsets",
                "compactionrl_summary_auxiliary_token_count",
            }
        )
    if summary_token_credit_coefficient > 0:
        required.update(
            {
                "metadata",
                "compactionrl_summary_token_credit_offsets",
                "compactionrl_summary_token_credit_positive_tokens",
                "compactionrl_summary_token_credit_negative_tokens",
                "compactionrl_summary_token_credit_absolute_mass",
            }
        )
    missing = sorted(required - set(rollout_data))
    _check(checks, "train_dump_has_advantage_inputs_and_outputs", not missing, {"missing": missing})

    summary_kl_tokens = 0
    actor_kl_denominator_tokens = 0
    summary_kl_segments = 0
    execution_kl_segments = 0
    if summary_only_kl_loss and not missing:
        kl_mask_errors: list[str] = []
        denominator_errors: list[str] = []
        rollout_ids_for_kl = rollout_data["rollout_ids"]
        sample_indices_for_kl = rollout_data["sample_indices"]
        actor_masks_for_kl = rollout_data["loss_masks"]
        kl_masks = rollout_data["compactionrl_kl_loss_masks"]
        rollout_mask_sums = rollout_data["rollout_mask_sums"]
        expected_length = len(rollout_ids_for_kl)
        if not all(
            len(field) == expected_length
            for field in (
                sample_indices_for_kl,
                actor_masks_for_kl,
                kl_masks,
                rollout_mask_sums,
            )
        ):
            kl_mask_errors.append("summary-KL train fields are sample-misaligned")
        else:
            for positions in _group_positions(
                rollout_ids_for_kl, sample_indices_for_kl
            ):
                expected_group_denom = sum(
                    sum(int(value) for value in _vector(actor_masks_for_kl[position]))
                    for position in positions
                )
                for position in positions:
                    actor_mask = [
                        int(value) for value in _vector(actor_masks_for_kl[position])
                    ]
                    kl_mask = [int(value) for value in _vector(kl_masks[position])]
                    if len(actor_mask) != len(kl_mask):
                        kl_mask_errors.append(
                            f"sample {sample_indices_for_kl[position]} KL mask length mismatch"
                        )
                        continue
                    order = _integer(sample_indices_for_kl[position]) % SEGMENT_INDEX_STRIDE
                    is_summary = order % 2 == 1
                    expected_mask = actor_mask if is_summary else [0] * len(actor_mask)
                    if kl_mask != expected_mask:
                        kl_mask_errors.append(
                            f"sample {sample_indices_for_kl[position]} has incorrect summary-only KL mask"
                        )
                    summary_kl_segments += int(is_summary)
                    execution_kl_segments += int(not is_summary)
                    summary_kl_tokens += sum(kl_mask)
                    actor_kl_denominator_tokens += sum(actor_mask)
                    denom_values = _vector(rollout_mask_sums[position])
                    if len(denom_values) != 1 or abs(
                        denom_values[0] - expected_group_denom
                    ) > 1e-9:
                        denominator_errors.append(
                            f"sample {sample_indices_for_kl[position]} denominator "
                            f"{denom_values!r} != {expected_group_denom}"
                        )
        _check(
            checks,
            "summary_only_kl_mask_matches_segment_kind",
            summary_kl_segments > 0
            and execution_kl_segments > 0
            and summary_kl_tokens > 0
            and not kl_mask_errors,
            {
                "summary_segments": summary_kl_segments,
                "execution_segments": execution_kl_segments,
                "summary_kl_tokens": summary_kl_tokens,
                "errors": kl_mask_errors[:20],
            },
        )
        _check(
            checks,
            "summary_only_kl_keeps_original_actor_denominator",
            actor_kl_denominator_tokens >= summary_kl_tokens > 0
            and not denominator_errors,
            {
                "summary_kl_tokens": summary_kl_tokens,
                "actor_denominator_tokens": actor_kl_denominator_tokens,
                "summary_kl_token_fraction": (
                    summary_kl_tokens / actor_kl_denominator_tokens
                    if actor_kl_denominator_tokens
                    else None
                ),
                "errors": denominator_errors[:20],
            },
        )

    parity_errors: list[str] = []
    expected_auxiliary_offsets = [0.0] * len(rollout_data.get("rollout_ids", []))
    auxiliary_offset_errors: list[str] = []
    auxiliary_token_count = 0
    if summary_fidelity_auxiliary_coefficient > 0 and not missing:
        expected_auxiliary_offsets = build_summary_fidelity_auxiliary_offsets(
            rollout_data["metadata"],
            rollout_data["sample_indices"],
            coefficient=summary_fidelity_auxiliary_coefficient,
        )
        observed_offsets = _vector(
            rollout_data["compactionrl_summary_auxiliary_offsets"]
        )
        if len(observed_offsets) != len(expected_auxiliary_offsets):
            auxiliary_offset_errors.append(
                "saved summary auxiliary offsets are sample-misaligned"
            )
        else:
            for position, (observed, expected) in enumerate(
                zip(observed_offsets, expected_auxiliary_offsets)
            ):
                if abs(observed - expected) > tolerance:
                    auxiliary_offset_errors.append(
                        f"sample {rollout_data['sample_indices'][position]} "
                        f"offset {observed:.6g} != {expected:.6g}"
                    )
        auxiliary_token_count = int(
            _vector(rollout_data["compactionrl_summary_auxiliary_token_count"])[0]
        )
        expected_auxiliary_token_count = sum(
            sum(bool(value) for value in _vector(rollout_data["loss_masks"][position]))
            for position, offset in enumerate(expected_auxiliary_offsets)
            if offset != 0.0
        )
        if auxiliary_token_count != expected_auxiliary_token_count:
            auxiliary_offset_errors.append(
                f"saved auxiliary token count {auxiliary_token_count} "
                f"!= {expected_auxiliary_token_count}"
            )
        _check(
            checks,
            "actor_summary_auxiliary_leave_one_out_parity",
            any(offset != 0.0 for offset in expected_auxiliary_offsets)
            and not auxiliary_offset_errors,
            {
                "nonzero_offset_samples": sum(
                    offset != 0.0 for offset in expected_auxiliary_offsets
                ),
                "auxiliary_token_count": auxiliary_token_count,
                "maximum_absolute_offset": max(
                    (abs(offset) for offset in expected_auxiliary_offsets),
                    default=0.0,
                ),
                "errors": auxiliary_offset_errors[:20],
            },
        )
    expected_token_credit_offsets = [
        [0.0] * len(_vector(mask))
        for mask in rollout_data.get("loss_masks", [])
    ]
    token_credit_positive_tokens = 0
    token_credit_negative_tokens = 0
    token_credit_absolute_mass = 0.0
    token_credit_errors: list[str] = []
    if summary_token_credit_coefficient > 0 and not missing:
        expected_token_credit_offsets = build_summary_token_credit_offsets(
            rollout_data["metadata"],
            rollout_data["sample_indices"],
            rollout_data["loss_masks"],
            coefficient=summary_token_credit_coefficient,
        )
        observed_offsets = _to_builtin(
            rollout_data["compactionrl_summary_token_credit_offsets"]
        )
        if len(observed_offsets) != len(expected_token_credit_offsets):
            token_credit_errors.append(
                "saved token-credit offsets are sample-misaligned"
            )
        else:
            for position, (observed_row, expected_row) in enumerate(
                zip(observed_offsets, expected_token_credit_offsets)
            ):
                observed_vector = _vector(observed_row)
                if len(observed_vector) != len(expected_row):
                    token_credit_errors.append(
                        f"sample {rollout_data['sample_indices'][position]} "
                        "token-credit vector is response-misaligned"
                    )
                    continue
                for token, (observed, expected) in enumerate(
                    zip(observed_vector, expected_row)
                ):
                    if abs(observed - expected) > tolerance:
                        token_credit_errors.append(
                            f"sample {rollout_data['sample_indices'][position]} "
                            f"token {token} credit {observed:.6g} != {expected:.6g}"
                        )
        enabled_expected = [
            offset
            for offsets, mask in zip(
                expected_token_credit_offsets,
                rollout_data["loss_masks"],
            )
            for offset, enabled in zip(offsets, _vector(mask))
            if bool(enabled)
        ]
        expected_positive = sum(offset > 0 for offset in enabled_expected)
        expected_negative = sum(offset < 0 for offset in enabled_expected)
        expected_absolute_mass = sum(abs(offset) for offset in enabled_expected)
        token_credit_positive_tokens = int(
            _vector(
                rollout_data[
                    "compactionrl_summary_token_credit_positive_tokens"
                ]
            )[0]
        )
        token_credit_negative_tokens = int(
            _vector(
                rollout_data[
                    "compactionrl_summary_token_credit_negative_tokens"
                ]
            )[0]
        )
        token_credit_absolute_mass = float(
            _vector(
                rollout_data["compactionrl_summary_token_credit_absolute_mass"]
            )[0]
        )
        if token_credit_positive_tokens != expected_positive:
            token_credit_errors.append(
                f"saved positive token count {token_credit_positive_tokens} "
                f"!= {expected_positive}"
            )
        if token_credit_negative_tokens != expected_negative:
            token_credit_errors.append(
                f"saved negative token count {token_credit_negative_tokens} "
                f"!= {expected_negative}"
            )
        if abs(token_credit_absolute_mass - expected_absolute_mass) > tolerance:
            token_credit_errors.append(
                f"saved absolute credit mass {token_credit_absolute_mass:.6g} "
                f"!= {expected_absolute_mass:.6g}"
            )
        _check(
            checks,
            "actor_summary_token_credit_parity",
            expected_positive > 0
            and expected_negative > 0
            and not token_credit_errors,
            {
                "positive_tokens": token_credit_positive_tokens,
                "negative_tokens": token_credit_negative_tokens,
                "absolute_credit_mass": token_credit_absolute_mass,
                "errors": token_credit_errors[:20],
            },
        )
    max_advantage_error = 0.0
    max_return_error = 0.0
    audited_groups = 0
    actor_masked_groups = 0
    actor_enabled_groups = 0
    actor_reward_alignment_errors: list[str] = []
    if not missing:
        rollout_ids = rollout_data["rollout_ids"]
        sample_indices = rollout_data["sample_indices"]
        fields = (
            "advantages",
            "returns",
            "values",
            "kl",
            "loss_masks",
            "rewards",
        )
        if actor_positive_reward_advantages_only:
            fields += ("raw_reward",)
        field_lengths = {field: len(rollout_data[field]) for field in fields}
        expected_length = len(rollout_ids)
        if any(length != expected_length for length in field_lengths.values()) or len(sample_indices) != expected_length:
            parity_errors.append(
                f"train fields are misaligned: expected={expected_length}, lengths={field_lengths}"
            )
        else:
            for positions in _group_positions(rollout_ids, sample_indices):
                actor_advantages_enabled = True
                if actor_positive_reward_advantages_only:
                    group_raw_rewards = []
                    for position in positions:
                        raw_reward = _vector(rollout_data["raw_reward"][position])
                        if len(raw_reward) != 1:
                            parity_errors.append(
                                f"sample {sample_indices[position]} does not have one scalar raw reward"
                            )
                            continue
                        group_raw_rewards.append(raw_reward[0])
                    if len(group_raw_rewards) == len(positions):
                        # Aggregate before deciding the logical-trajectory
                        # actor mask. This supports both repeated and sparse
                        # terminal raw-reward transports.
                        actor_advantages_enabled = any(
                            reward > actor_reward_threshold
                            for reward in group_raw_rewards
                        )
                        if actor_advantages_enabled:
                            actor_enabled_groups += 1
                        else:
                            actor_masked_groups += 1
                signals = []
                prepared = []
                joined_rollout_rewards = []
                for position in positions:
                    policy_mask = [
                        bool(value)
                        for value in _vector(rollout_data["loss_masks"][position])
                    ]
                    values = _vector(rollout_data["values"][position])
                    kls = _vector(rollout_data["kl"][position])
                    advantages = _vector(rollout_data["advantages"][position])
                    returns = _vector(rollout_data["returns"][position])
                    lengths = {
                        len(policy_mask),
                        len(values),
                        len(kls),
                        len(advantages),
                        len(returns),
                    }
                    if len(lengths) != 1:
                        parity_errors.append(
                            f"sample {sample_indices[position]} response tensors are misaligned: {sorted(lengths)}"
                        )
                        continue
                    sample_index = _integer(sample_indices[position])
                    rollout_sample = next(
                        (
                            sample
                            for sample in trainable_samples
                            if _integer(sample.get("index")) == sample_index
                        ),
                        None,
                    )
                    kind = _kind(rollout_sample) if rollout_sample is not None else "unknown"
                    if kind not in {"execution", "summary"}:
                        parity_errors.append(
                            f"sample {sample_index} cannot be joined to rollout segment metadata"
                        )
                        continue
                    if actor_positive_reward_advantages_only:
                        joined_reward = _vector(rollout_sample.get("reward"))
                        if len(joined_reward) != 1:
                            actor_reward_alignment_errors.append(
                                f"sample {sample_index} does not have one scalar rollout reward"
                            )
                        else:
                            joined_rollout_rewards.append(joined_reward[0])
                    value_mask = (
                        [True] * len(policy_mask)
                        if kind == "summary" and not train_summaries
                        else policy_mask
                    )
                    optimized_values = [
                        value for value, enabled in zip(values, value_mask) if enabled
                    ]
                    optimized_kls = [
                        value for value, enabled in zip(kls, value_mask) if enabled
                    ]
                    token_rewards = [-kl_coefficient * value for value in optimized_kls]
                    if not token_rewards:
                        parity_errors.append(
                            f"sample {sample_indices[position]} has no critic-enabled token"
                        )
                        continue
                    if value_target_mode == "reported_local" or position == positions[-1]:
                        token_rewards[-1] += float(
                            _to_builtin(rollout_data["rewards"][position])
                        )
                    signals.append(
                        SegmentSignals(tuple(token_rewards), tuple(optimized_values), kind=kind)
                    )
                    prepared.append(
                        (
                            position,
                            kind,
                            policy_mask,
                            value_mask,
                            values,
                            advantages,
                            returns,
                        )
                    )
                if len(signals) != len(positions):
                    continue
                if (
                    actor_positive_reward_advantages_only
                    and len(joined_rollout_rewards) == len(positions)
                ):
                    rollout_reward_enabled = any(
                        reward > actor_reward_threshold
                        for reward in joined_rollout_rewards
                    )
                    if rollout_reward_enabled != actor_advantages_enabled:
                        actor_reward_alignment_errors.append(
                            f"rollout {rollout_ids[positions[0]]} raw-reward actor flag "
                            f"{actor_advantages_enabled} disagrees with saved rollout reward "
                            f"flag {rollout_reward_enabled}"
                        )
                estimates = (
                    cross_trajectory_gae(
                        signals,
                        gamma=gamma,
                        alpha=alpha,
                        correction_mode=correction_mode,
                    )
                    if value_target_mode == "reported_local"
                    else stitched_trajectory_gae(signals, gamma=gamma, alpha=alpha)
                )
                for estimate, (
                    position,
                    kind,
                    policy_mask,
                    value_mask,
                    values,
                    advantages,
                    returns,
                ) in zip(estimates, prepared):
                    expected_advantages = iter(estimate.advantages)
                    expected_returns = iter(estimate.returns)
                    for token, enabled in enumerate(value_mask):
                        unmasked_advantage = (
                            next(expected_advantages) if enabled else 0.0
                        )
                        expected_advantage = (
                            unmasked_advantage
                            if actor_advantages_enabled
                            else 0.0
                        )
                        if (
                            kind == "summary"
                            and policy_mask[token]
                            and summary_fidelity_auxiliary_coefficient > 0
                        ):
                            expected_advantage += expected_auxiliary_offsets[position]
                        if (
                            kind == "summary"
                            and policy_mask[token]
                            and summary_token_credit_coefficient > 0
                        ):
                            expected_advantage += expected_token_credit_offsets[
                                position
                            ][token]
                        expected_return = next(expected_returns) if enabled else 0.0
                        advantage_error = abs(advantages[token] - expected_advantage)
                        return_error = abs(returns[token] - expected_return)
                        max_advantage_error = max(max_advantage_error, advantage_error)
                        max_return_error = max(max_return_error, return_error)
                        if advantage_error > tolerance or return_error > tolerance:
                            parity_errors.append(
                                f"sample {sample_indices[position]} token {token}: "
                                f"adv_error={advantage_error:.3g}, return_error={return_error:.3g}"
                            )
                    if not train_summaries and not any(policy_mask):
                        value_mask_sum = sum(value_mask)
                        if value_mask_sum != len(policy_mask):
                            parity_errors.append(
                                f"sample {sample_indices[position]} summary critic mask is incomplete"
                            )
                audited_groups += 1
    _check(
        checks,
        "cross_trajectory_gae_numerical_parity",
        audited_groups > 0 and not parity_errors,
        {
            "audited_groups": audited_groups,
            "max_advantage_error": max_advantage_error,
            "max_return_error": max_return_error,
            "tolerance": tolerance,
            "errors": parity_errors[:20],
        },
    )
    if actor_positive_reward_advantages_only:
        _check(
            checks,
            "raw_reward_aligned_with_saved_logical_trajectory",
            not actor_reward_alignment_errors,
            {"errors": actor_reward_alignment_errors[:20]},
        )
        actor_mask_detail = {
            "masked_logical_rollouts": actor_masked_groups,
            "enabled_logical_rollouts": actor_enabled_groups,
            "actor_reward_threshold": actor_reward_threshold,
        }
        actor_mask_passed = (
            actor_masked_groups > 0 and actor_enabled_groups > 0 and not parity_errors
        )
        if (
            summary_fidelity_auxiliary_coefficient > 0
            or summary_token_credit_coefficient > 0
        ):
            _check(
                checks,
                "below_threshold_task_advantages_masked_before_summary_auxiliary",
                actor_mask_passed,
                {
                    **actor_mask_detail,
                    "summary_fidelity_auxiliary_coefficient": (
                        summary_fidelity_auxiliary_coefficient
                    ),
                    "summary_token_credit_coefficient": (
                        summary_token_credit_coefficient
                    ),
                },
            )
        else:
            _check(
                checks,
                "zero_reward_actor_advantages_masked_after_gae",
                actor_mask_passed,
                actor_mask_detail,
            )
            # Accurate name for signed-reward experiments; retain the legacy
            # check above for phase-5/6 artifact and gate compatibility.
            _check(
                checks,
                "nonpositive_reward_actor_advantages_masked_after_gae",
                actor_mask_passed,
                actor_mask_detail,
            )
            _check(
                checks,
                "below_threshold_actor_advantages_masked_after_gae",
                actor_mask_passed,
                actor_mask_detail,
            )

    actor_grad_norms = [
        float(value) for name, value in grad_norms.items() if "actor" in name.lower()
    ]
    critic_grad_norms = [
        float(value) for name, value in grad_norms.items() if "critic" in name.lower()
    ]
    reward_values = [
        _vector(value)[0] for value in rollout_data.get("rewards", []) if _vector(value)
    ]
    if expect_actor_skipped:
        _check(
            checks,
            "actor_optimizer_skipped_zero_positive_reward_batch",
            bool(reward_values)
            and not any(value > actor_reward_threshold for value in reward_values)
            and not actor_grad_norms,
            {"actor_grad_norms": actor_grad_norms, "rewards": reward_values},
        )
    else:
        _check(
            checks,
            "actor_optimizer_received_nonzero_finite_gradient",
            _finite_nonzero(actor_grad_norms),
            actor_grad_norms,
        )
    _check(
        checks,
        "critic_optimizer_received_nonzero_finite_gradient",
        _finite_nonzero(critic_grad_norms),
        critic_grad_norms,
    )
    tracker_files = [path for path in checkpoint_files if path.endswith("latest_checkpointed_iteration.txt")]
    _check(
        checks,
        "post_update_checkpoint_written",
        bool(tracker_files),
        {"tracker_files": tracker_files, "file_count": len(checkpoint_files)},
    )
    if summary_token_credit_coefficient > 0:
        normalized_trackers = [
            path.replace("\\", "/") for path in tracker_files
        ]
        actor_trackers = [
            path for path in normalized_trackers if "/critic/" not in f"/{path}"
        ]
        critic_trackers = [
            path for path in normalized_trackers if "/critic/" in f"/{path}"
        ]
        _check(
            checks,
            "actor_and_critic_checkpoint_trackers_present",
            bool(actor_trackers) and bool(critic_trackers),
            {
                "actor_trackers": actor_trackers,
                "critic_trackers": critic_trackers,
            },
        )

    failed = [check["name"] for check in checks if not check["passed"]]
    return {
        "schema_version": 1,
        "value_target_mode": value_target_mode,
        "correction_mode": correction_mode,
        "expect_actor_skipped": expect_actor_skipped,
        "actor_positive_reward_advantages_only": actor_positive_reward_advantages_only,
        "actor_reward_threshold": actor_reward_threshold,
        "summary_only_kl_loss": summary_only_kl_loss,
        "summary_fidelity_auxiliary_coefficient": (
            summary_fidelity_auxiliary_coefficient
        ),
        "summary_token_credit_coefficient": summary_token_credit_coefficient,
        "passed": not failed,
        "failed_checks": failed,
        "checks": checks,
        "summary": {
            "completed_samples": len(completed_samples),
            "trainable_samples": len(trainable_samples),
            "logical_rollouts": len(rollout_groups),
            "compact_logical_rollouts": len(compact_groups),
            "audited_train_groups": audited_groups,
            "actor_advantage_masked_logical_rollouts": actor_masked_groups,
            "actor_advantage_enabled_logical_rollouts": actor_enabled_groups,
            "summary_kl_tokens": summary_kl_tokens,
            "actor_kl_denominator_tokens": actor_kl_denominator_tokens,
            "summary_auxiliary_token_count": auxiliary_token_count,
            "summary_token_credit_positive_tokens": (
                token_credit_positive_tokens
            ),
            "summary_token_credit_negative_tokens": (
                token_credit_negative_tokens
            ),
            "summary_token_credit_absolute_mass": token_credit_absolute_mass,
            "max_advantage_error": max_advantage_error,
            "max_return_error": max_return_error,
            "actor_grad_norms": actor_grad_norms,
            "critic_grad_norms": critic_grad_norms,
            "checkpoint_file_count": len(checkpoint_files),
            "reward_sample_count": len(reward_values),
            "positive_reward_samples": sum(value > 0 for value in reward_values),
            "mean_task_reward": (
                sum(reward_values) / len(reward_values) if reward_values else None
            ),
        },
    }


def _load_grad_norms(pattern: str) -> dict[str, float]:
    norms = {}
    for path in sorted(glob.glob(pattern)):
        value = load_artifact(path)
        norms[Path(path).name] = float(_to_builtin(value))
    return norms


def _file_record(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path), "size_bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout-dump", required=True)
    parser.add_argument("--train-dump", required=True)
    parser.add_argument("--grad-norm-glob", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--train-log")
    parser.add_argument("--expected-critic-updates", type=int, default=1)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=1.5)
    parser.add_argument("--kl-coefficient", type=float, default=0.0)
    parser.add_argument("--tolerance", type=float, default=5e-5)
    parser.add_argument("--summary-mode", choices=("full", "masked"), default="full")
    parser.add_argument("--expected-deterministic-sampling", action="store_true")
    parser.add_argument("--expected-deterministic-training", action="store_true")
    parser.add_argument("--expect-actor-skipped", action="store_true")
    parser.add_argument(
        "--actor-positive-reward-advantages-only",
        action="store_true",
    )
    parser.add_argument("--actor-reward-threshold", type=float, default=0.0)
    parser.add_argument("--summary-only-kl-loss", action="store_true")
    parser.add_argument(
        "--summary-fidelity-auxiliary-coefficient",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--summary-token-credit-coefficient",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--value-target-mode",
        choices=("reported_local", "stitched_bootstrap"),
        default="reported_local",
    )
    parser.add_argument(
        "--correction-mode",
        choices=("source_lambda", "tokenwise_lambda"),
        default="source_lambda",
    )
    args = parser.parse_args()

    checkpoint_paths = [path for path in sorted(Path(args.checkpoint_dir).rglob("*")) if path.is_file()]
    checkpoint_files = [str(path) for path in checkpoint_paths]
    grad_norm_paths = [Path(path) for path in sorted(glob.glob(args.grad_norm_glob))]
    report = audit_payloads(
        load_artifact(args.rollout_dump),
        load_artifact(args.train_dump),
        grad_norms=_load_grad_norms(args.grad_norm_glob),
        checkpoint_files=checkpoint_files,
        gamma=args.gamma,
        alpha=args.alpha,
        kl_coefficient=args.kl_coefficient,
        tolerance=args.tolerance,
        train_summaries=args.summary_mode == "full",
        value_target_mode=args.value_target_mode,
        correction_mode=args.correction_mode,
        deterministic_sampling=args.expected_deterministic_sampling,
        expect_actor_skipped=args.expect_actor_skipped,
        actor_positive_reward_advantages_only=(
            args.actor_positive_reward_advantages_only
        ),
        actor_reward_threshold=args.actor_reward_threshold,
        summary_only_kl_loss=args.summary_only_kl_loss,
        summary_fidelity_auxiliary_coefficient=(
            args.summary_fidelity_auxiliary_coefficient
        ),
        summary_token_credit_coefficient=args.summary_token_credit_coefficient,
    )
    critic_metrics = []
    if args.train_log:
        train_log_text = Path(args.train_log).read_text(
            encoding="utf-8", errors="replace"
        )
        critic_metrics = critic_update_metrics(train_log_text)
        _check(
            report["checks"],
            "configured_critic_updates_completed",
            len(critic_metrics) == args.expected_critic_updates,
            {
                "expected": args.expected_critic_updates,
                "observed": len(critic_metrics),
                "updates": critic_metrics,
            },
        )
        report["failed_checks"] = [
            check["name"] for check in report["checks"] if not check["passed"]
        ]
        report["passed"] = not report["failed_checks"]
        report["summary"]["critic_update_metrics"] = critic_metrics
        if args.expected_deterministic_training:
            marker_count = deterministic_training_marker_count(train_log_text)
            _check(
                report["checks"],
                "actor_and_critic_deterministic_training_mode_observed",
                marker_count >= 2,
                {"expected_minimum_role_initializations": 2, "observed": marker_count},
            )
            report["failed_checks"] = [
                check["name"] for check in report["checks"] if not check["passed"]
            ]
            report["passed"] = not report["failed_checks"]
    tracker_paths = [path for path in checkpoint_paths if path.name == "latest_checkpointed_iteration.txt"]
    if args.expect_actor_skipped:
        tracker_values = {
            str(path): path.read_text(encoding="utf-8").strip()
            for path in tracker_paths
        }
        _check(
            report["checks"],
            "actor_and_critic_checkpoint_trackers_aligned_after_skip",
            len(tracker_values) >= 2 and len(set(tracker_values.values())) == 1,
            tracker_values,
        )
        report["failed_checks"] = [
            check["name"] for check in report["checks"] if not check["passed"]
        ]
        report["passed"] = not report["failed_checks"]
    report["artifact_inventory"] = {
        "rollout_dump": _file_record(args.rollout_dump),
        "train_dump": _file_record(args.train_dump),
        "train_log": _file_record(args.train_log) if args.train_log else None,
        "grad_norms": [_file_record(path) for path in grad_norm_paths],
        "checkpoint_trackers": [_file_record(path) for path in tracker_paths],
        "checkpoint_tree": {
            "file_count": len(checkpoint_paths),
            "total_bytes": sum(path.stat().st_size for path in checkpoint_paths),
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
