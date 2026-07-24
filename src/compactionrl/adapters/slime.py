"""A thin CompactionRL advantage hook for current public THUDM/slime.

This module deliberately imports torch, Megatron, and slime only inside the
hook, so the framework-neutral package and tests remain dependency-free.

Expected slime contract (audited at commit fb42ae45, 2026-07-15):

* each logical rollout returns chronological ``list[Sample]`` segments;
* siblings share ``Sample.rollout_id`` and the final task reward;
* ``loss_mask=1`` only on policy-sampled assistant/summary tokens;
* PPO is enabled, so ``rollout_data['values']`` exists;
* ``--calculate-per-token-loss`` is enabled outside this hook.

The rollout integration encodes chronological segment order in ``Sample.index``;
slime transports it as ``sample_indices`` even when dynamic packing reorders
samples. See docs/SLIME_INTEGRATION.md.

The summary-loss-masked arm keeps summary siblings in the batch with an actor
mask of zero.  This hook reconstructs a separate critic mask for those sampled
summary tokens.  A small pinned-slime patch preserves this custom hook on the
critic role and lets the critic perform the report's two updates per actor
update.
"""

from __future__ import annotations

import math


SEGMENT_INDEX_STRIDE = 1000


def _iter_scalar_numbers(value):
    """Yield Python floats from slime's CPU-side scalar reward containers."""

    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_scalar_numbers(item)
        return
    if hasattr(value, "numel"):
        if int(value.numel()) != 1:
            raise ValueError("CompactionRL reward gate expects scalar rewards")
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"CompactionRL reward gate received non-scalar reward {value!r}")
    yield float(value)


def actor_batch_has_positive_raw_reward(
    rollout_data_ref,
    *,
    object_getter=None,
    threshold: float = 0.0,
) -> bool:
    """Return whether a slime rollout batch contains positive scalar return.

    This is an opt-in reward guard used by the pinned slime patch. The driver
    receives one ``Box`` per data-parallel rank; each box's payload carries the
    unsplit ``raw_reward`` vector. Reading raw rather than normalized rewards
    keeps the decision independent of framework-side reward centering. In a
    dense-reward batch admitted by any positive trajectory, negative
    trajectories remain training data. ``object_getter`` is injectable so the
    contract is testable without importing Ray.
    """

    threshold = float(threshold)
    if not math.isfinite(threshold):
        raise ValueError("CompactionRL actor reward threshold must be finite")
    if object_getter is None:
        import ray

        object_getter = ray.get
    saw_reward = False
    for rank_ref in rollout_data_ref:
        inner = getattr(rank_ref, "inner", rank_ref)
        payload = object_getter(inner)
        if "raw_reward" not in payload:
            raise KeyError("CompactionRL actor reward gate requires raw_reward")
        for reward in _iter_scalar_numbers(payload["raw_reward"]):
            saw_reward = True
            if reward > threshold:
                return True
    if not saw_reward:
        raise ValueError("CompactionRL actor reward gate received an empty reward batch")
    return False


def sync_override_scheduler_param_groups(
    args,
    rollout_id,
    step_id,
    model,
    optimizer,
    opt_param_scheduler,
) -> None:
    """Make a resumed optimizer honor role-specific scheduler overrides.

    Megatron optimizer checkpoints include each parameter group's ``max_lr``.
    After a resume, ``OptimizerParamScheduler.get_lr`` prefers that restored
    group value over the scheduler's overridden ``max_lr``.  This one-time
    pre-train hook synchronizes default-schedule groups to the current role
    arguments while preserving optimizer moments and any explicitly custom LR
    groups.
    """

    del rollout_id, step_id, model
    if not bool(getattr(args, "override_opt_param_scheduler", False)):
        return
    marker = "_compactionrl_override_scheduler_groups_synced"
    if bool(getattr(optimizer, marker, False)):
        return

    max_lr = float(args.lr)
    min_lr = getattr(args, "min_lr", None)
    for param_group in optimizer.param_groups:
        if not bool(param_group.get("default_config", True)):
            continue
        param_group["max_lr"] = max_lr
        if min_lr is not None:
            param_group["min_lr"] = float(min_lr)

    # Recompute the live ``lr``/``weight_decay`` fields without advancing the
    # restored sample counter.
    opt_param_scheduler.step(increment=0)
    setattr(optimizer, marker, True)


def _length_adaptive_lambda(length: int, alpha: float) -> float:
    if length <= 0:
        raise ValueError("every CompactionRL segment needs an optimized token")
    return 1.0 - 1.0 / (alpha * length)


def _ordered_group_indices(rollout_ids, sample_indices=None) -> list[list[int]]:
    """Group by logical rollout and restore chronological segment order."""

    def as_int(value) -> int:
        return int(value.item()) if hasattr(value, "item") else int(value)

    groups: dict[int, list[int]] = {}
    for position, rollout_id in enumerate(rollout_ids):
        groups.setdefault(as_int(rollout_id), []).append(position)

    if sample_indices is None:
        return list(groups.values())
    if len(sample_indices) != len(rollout_ids):
        raise ValueError("slime sample_indices and rollout_ids are misaligned")

    ordered = []
    for positions in groups.values():
        indices = [as_int(sample_indices[position]) for position in positions]
        if len(set(indices)) != len(indices):
            raise ValueError("CompactionRL siblings need unique chronological Sample.index values")
        ordered.append(
            sorted(positions, key=lambda position: as_int(sample_indices[position]))
        )
    return ordered


def _group_segment_kinds(indices, sample_indices=None) -> list[str]:
    """Recover execution/summary kind from the rollout's ordering channel."""

    if sample_indices is None:
        orders = list(range(len(indices)))
    else:
        orders = []
        for position in indices:
            value = sample_indices[position]
            sample_index = int(value.item()) if hasattr(value, "item") else int(value)
            orders.append(sample_index % SEGMENT_INDEX_STRIDE)
    return ["summary" if order % 2 else "execution" for order in orders]


def build_summary_only_kl_masks(loss_masks, sample_indices) -> list[list[int]]:
    """Keep reference-KL only on sampled summary tokens.

    The returned mask is deliberately a *numerator mask* only.  The pinned
    slime loss patch continues to normalize it with the original actor
    ``rollout_mask_sums``.  Consequently this option removes execution-token
    KL without increasing the effective coefficient when summaries are short.

    ``Sample.index`` is the integration's stable segment-order channel.  Its
    order modulo :data:`SEGMENT_INDEX_STRIDE` is even for execution segments
    and odd for summary segments, including after dynamic packing reorders the
    samples.
    """

    if sample_indices is None:
        raise KeyError("summary-only KL requires slime sample_indices")
    if len(loss_masks) != len(sample_indices):
        raise ValueError("slime loss_masks and sample_indices are misaligned")

    output = []
    for loss_mask, sample_index in zip(loss_masks, sample_indices):
        try:
            mask_values = list(loss_mask)
        except TypeError as error:
            raise TypeError("every slime loss mask must be a token sequence") from error

        normalized = []
        for value in mask_values:
            scalar = value.item() if hasattr(value, "item") else value
            if isinstance(scalar, bool):
                scalar = int(scalar)
            if not isinstance(scalar, int) or scalar not in {0, 1}:
                raise ValueError("summary-only KL requires binary actor loss masks")
            normalized.append(scalar)

        scalar_index = sample_index.item() if hasattr(sample_index, "item") else sample_index
        try:
            integer_index = int(scalar_index)
        except (TypeError, ValueError) as error:
            raise TypeError("summary-only KL requires integer sample_indices") from error
        if integer_index != scalar_index:
            raise ValueError("summary-only KL requires integer sample_indices")

        is_summary = (integer_index % SEGMENT_INDEX_STRIDE) % 2 == 1
        output.append(normalized if is_summary else [0] * len(normalized))

    return output


def build_summary_fidelity_auxiliary_offsets(
    metadata,
    sample_indices,
    *,
    coefficient: float,
) -> list[float]:
    """Build actor-only leave-one-out summary-quality advantages.

    Each sampled summary is compared with summaries at the same compaction
    position in the other logical rollouts in the batch.  The leave-one-out
    baseline is independent of the current sampled action, unlike a mean that
    includes the sample itself. Execution segments and singleton comparison
    sets receive zero auxiliary advantage.

    This helper only returns scalar offsets. The advantage hook applies them
    after task-trajectory admission and only to actor-enabled summary tokens;
    critic returns are never modified.
    """

    coefficient = float(coefficient)
    if not math.isfinite(coefficient) or coefficient < 0.0:
        raise ValueError(
            "CompactionRL summary auxiliary coefficient must be finite and non-negative"
        )
    if metadata is None:
        raise KeyError("CompactionRL summary auxiliary requires slime metadata")
    if sample_indices is None:
        raise KeyError("CompactionRL summary auxiliary requires slime sample_indices")
    if len(metadata) != len(sample_indices):
        raise ValueError("slime metadata and sample_indices are misaligned")

    offsets = [0.0] * len(sample_indices)
    scores_by_order: dict[int, list[tuple[int, float]]] = {}
    for position, (entry, sample_index) in enumerate(zip(metadata, sample_indices)):
        scalar_index = sample_index.item() if hasattr(sample_index, "item") else sample_index
        integer_index = int(scalar_index)
        if integer_index != scalar_index:
            raise ValueError("summary auxiliary requires integer sample_indices")
        segment_order = integer_index % SEGMENT_INDEX_STRIDE
        if segment_order % 2 == 0:
            continue
        if not isinstance(entry, dict):
            raise TypeError("summary auxiliary metadata entries must be dictionaries")
        if "compactionrl_summary_fidelity_f1" not in entry:
            raise KeyError(
                "summary auxiliary requires compactionrl_summary_fidelity_f1 "
                "for every summary segment"
            )
        score = float(entry["compactionrl_summary_fidelity_f1"])
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError("summary auxiliary fidelity scores must be in [0, 1]")
        scores_by_order.setdefault(segment_order, []).append((position, score))

    for peers in scores_by_order.values():
        if len(peers) < 2:
            continue
        score_sum = sum(score for _, score in peers)
        peer_count = len(peers) - 1
        for position, score in peers:
            leave_one_out_baseline = (score_sum - score) / peer_count
            offsets[position] = coefficient * (score - leave_one_out_baseline)
    return offsets


def build_summary_token_credit_offsets(
    metadata,
    sample_indices,
    loss_masks,
    *,
    coefficient: float,
) -> list[list[float]]:
    """Build actor-only token-local summary-quality offsets.

    The rollout integration supplies raw per-token credit with each supported
    occurrence summing to ``+1`` and each repeated or unsupported occurrence
    summing to ``-1``. This helper validates alignment and applies the frozen
    coefficient. Execution segments receive an all-zero vector.
    """

    coefficient = float(coefficient)
    if not math.isfinite(coefficient) or coefficient < 0.0:
        raise ValueError(
            "CompactionRL summary token-credit coefficient must be finite "
            "and non-negative"
        )
    if metadata is None:
        raise KeyError("CompactionRL summary token credit requires slime metadata")
    if sample_indices is None:
        raise KeyError(
            "CompactionRL summary token credit requires slime sample_indices"
        )
    if len(metadata) != len(sample_indices) or len(loss_masks) != len(sample_indices):
        raise ValueError(
            "slime metadata, loss_masks, and sample_indices are misaligned"
        )

    output = []
    for entry, sample_index, loss_mask in zip(
        metadata,
        sample_indices,
        loss_masks,
    ):
        scalar_index = sample_index.item() if hasattr(sample_index, "item") else sample_index
        integer_index = int(scalar_index)
        if integer_index != scalar_index:
            raise ValueError("summary token credit requires integer sample_indices")
        mask_length = len(loss_mask)
        segment_order = integer_index % SEGMENT_INDEX_STRIDE
        if segment_order % 2 == 0:
            output.append([0.0] * mask_length)
            continue
        if not isinstance(entry, dict):
            raise TypeError("summary token-credit metadata entries must be dictionaries")
        if "compactionrl_summary_token_credit" not in entry:
            raise KeyError(
                "summary token credit requires compactionrl_summary_token_credit "
                "for every summary segment"
            )
        raw_credit = list(entry["compactionrl_summary_token_credit"])
        if len(raw_credit) != mask_length:
            raise ValueError(
                "summary token credit and actor loss mask are misaligned"
            )
        scaled = []
        for value in raw_credit:
            scalar = float(value.item()) if hasattr(value, "item") else float(value)
            if not math.isfinite(scalar) or not -1.0 <= scalar <= 1.0:
                raise ValueError("raw summary token credit must be finite and in [-1, 1]")
            scaled.append(coefficient * scalar)
        output.append(scaled)
    return output


def _positive_reward_group_flags(
    groups,
    raw_rewards,
    *,
    threshold: float = 0.0,
) -> list[bool]:
    """Classify logical rollouts from their unnormalized task rewards.

    ``raw_reward`` is sample aligned, but live slime may transport a sparse
    terminal task reward: earlier compact siblings carry zero while the final
    sibling carries the shaped reward. A logical trajectory is therefore
    positive when *any* sibling has raw reward above ``threshold``; zero and
    negative logical returns are disabled. This also matches the existing
    batch-level actor gate, which admits a batch when any sample has positive
    raw reward.
    """

    threshold = float(threshold)
    if not math.isfinite(threshold):
        raise ValueError("CompactionRL actor reward threshold must be finite")
    if raw_rewards is None:
        raise KeyError(
            "CompactionRL positive-trajectory actor advantages require raw_reward"
        )
    if sum(len(indices) for indices in groups) != len(raw_rewards):
        raise ValueError("slime raw_reward and grouped rollout samples are misaligned")

    flags = []
    for indices in groups:
        group_rewards = []
        for index in indices:
            rewards = list(_iter_scalar_numbers(raw_rewards[index]))
            if len(rewards) != 1:
                raise ValueError(
                    "CompactionRL logical trajectory masking expects one scalar raw reward per sample"
                )
            group_rewards.append(rewards[0])
        flags.append(any(reward > threshold for reward in group_rewards))
    return flags


def _tokenwise_correction_factors(counts, lambdas, gamma: float) -> list[float]:
    """Exact zero-critic boundary factors for per-segment lambdas."""

    corrections = [1.0] * len(counts)
    for index in range(len(counts) - 2, -1, -1):
        corrections[index] = (
            gamma
            * lambdas[index]
            * (gamma * lambdas[index + 1]) ** (counts[index + 1] - 1)
            * corrections[index + 1]
        )
    return corrections


def compactionrl_advantages(args, rollout_data) -> None:
    """Populate ``advantages`` and ``returns`` using cross-trajectory GAE.

    Configure with::

        --advantage-estimator ppo
        --custom-advantage-function-path compactionrl.adapters.slime.compactionrl_advantages
        --calculate-per-token-loss

    By default this applies the report's per-segment length-adaptive lambda
    with alpha=1.5.  A custom slime config may set
    ``compactionrl_length_adaptive_lambda=false`` to use ``args.lambd`` or set
    ``compactionrl_alpha`` to test another alpha.
    """

    import torch
    from megatron.core import mpu

    values = rollout_data["values"]
    scalar_rewards = rollout_data["rewards"]
    loss_masks = rollout_data["loss_masks"]
    rollout_ids = rollout_data["rollout_ids"]
    sample_indices = rollout_data.get("sample_indices")
    total_lengths = rollout_data["total_lengths"]
    response_lengths = rollout_data["response_lengths"]
    kls = rollout_data["kl"]

    if len(values) != len(rollout_ids):
        raise ValueError("slime values and rollout_ids are misaligned")

    cp_size = mpu.get_context_parallel_world_size()
    dp_size = mpu.get_data_parallel_world_size(with_context_parallel=False)
    if dp_size != 1:
        raise RuntimeError(
            "CompactionRL compact siblings may be split across slime data-parallel ranks. "
            "Use actor/critic DP=1 (for example TP=2 on two GPUs) until slime transports "
            "whole-rollout advantage metadata across DP ranks."
        )
    if cp_size > 1:
        from slime.backends.megatron_utils.cp_utils import all_gather_with_cp, slice_log_prob_with_cp

        full_values = [
            all_gather_with_cp(value, total_length, response_length)
            for value, total_length, response_length in zip(
                values, total_lengths, response_lengths
            )
        ]
        full_kls = [
            all_gather_with_cp(kl, total_length, response_length)
            for kl, total_length, response_length in zip(kls, total_lengths, response_lengths)
        ]
    else:
        full_values = values
        full_kls = kls

    groups = _ordered_group_indices(rollout_ids, sample_indices)

    use_adaptive = getattr(args, "compactionrl_length_adaptive_lambda", True)
    alpha = float(getattr(args, "compactionrl_alpha", 1.5))
    gamma = float(args.gamma)
    kl_coefficient = float(args.kl_coef)
    value_target_mode = str(
        getattr(args, "compactionrl_value_target_mode", "reported_local")
    )
    correction_mode = str(
        getattr(args, "compactionrl_cross_correction_mode", "source_lambda")
    )
    training_role = str(getattr(args, "compactionrl_training_role", "actor"))
    actor_positive_reward_advantages_only = bool(
        getattr(
            args,
            "compactionrl_actor_positive_reward_advantages_only",
            False,
        )
    )
    actor_reward_threshold = float(
        getattr(args, "compactionrl_actor_reward_threshold", 0.0)
    )
    if not math.isfinite(actor_reward_threshold):
        raise ValueError("compactionrl_actor_reward_threshold must be finite")
    value_train_summaries = bool(
        getattr(args, "compactionrl_value_train_summaries", True)
    )
    summary_auxiliary_coefficient = float(
        getattr(args, "compactionrl_summary_fidelity_auxiliary_coefficient", 0.0)
    )
    if not math.isfinite(summary_auxiliary_coefficient) or summary_auxiliary_coefficient < 0:
        raise ValueError(
            "compactionrl_summary_fidelity_auxiliary_coefficient must be finite "
            "and non-negative"
        )
    summary_token_credit_coefficient = float(
        getattr(args, "compactionrl_summary_token_credit_coefficient", 0.0)
    )
    if (
        not math.isfinite(summary_token_credit_coefficient)
        or summary_token_credit_coefficient < 0
    ):
        raise ValueError(
            "compactionrl_summary_token_credit_coefficient must be finite "
            "and non-negative"
        )
    if summary_auxiliary_coefficient > 0.0 and summary_token_credit_coefficient > 0.0:
        raise ValueError(
            "scalar summary auxiliary and token-local summary credit are mutually exclusive"
        )
    if value_target_mode not in {"reported_local", "stitched_bootstrap"}:
        raise ValueError(
            "compactionrl_value_target_mode must be 'reported_local' or 'stitched_bootstrap'"
        )
    if correction_mode not in {"source_lambda", "tokenwise_lambda"}:
        raise ValueError(
            "compactionrl_cross_correction_mode must be 'source_lambda' or 'tokenwise_lambda'"
        )
    if training_role not in {"actor", "critic"}:
        raise ValueError("compactionrl_training_role must be 'actor' or 'critic'")

    # Actor masks come from Sample.loss_mask. A masked summary remains a real
    # sampled segment, so the critic gets a separate all-generated-token mask.
    value_masks = [mask.clone() for mask in loss_masks]
    for indices in groups:
        kinds = _group_segment_kinds(indices, sample_indices)
        for index, kind in zip(indices, kinds):
            if kind == "summary" and value_train_summaries:
                value_masks[index] = torch.ones_like(loss_masks[index])

    output_advantages = [None] * len(values)
    output_returns = [None] * len(values)
    diagnostic_full_returns = [None] * len(values)
    boundary_gaps = []

    with torch.no_grad():
        for indices in groups:
            masks = [
                value_masks[index].to(device=full_values[index].device, dtype=torch.bool)
                for index in indices
            ]
            segment_values = [
                full_values[index][mask] for index, mask in zip(indices, masks)
            ]
            segment_kls = [
                full_kls[index][mask] for index, mask in zip(indices, masks)
            ]
            optimized_counts = [int(mask.sum().item()) for mask in masks]
            if any(count <= 0 for count in optimized_counts):
                raise ValueError(
                    "every CompactionRL segment must contain a critic-enabled assistant token"
                )

            gae_lambdas = [
                _length_adaptive_lambda(count, alpha)
                if use_adaptive
                else float(args.lambd)
                for count in optimized_counts
            ]

            later_counts = []
            running = 0
            for count in reversed(optimized_counts):
                later_counts.append(running)
                running += count
            later_counts.reverse()

            if correction_mode == "tokenwise_lambda":
                corrections = _tokenwise_correction_factors(
                    optimized_counts, gae_lambdas, gamma
                )
            else:
                corrections = [
                    (gamma * gae_lambda) ** later_count
                    for gae_lambda, later_count in zip(gae_lambdas, later_counts)
                ]

            for left_values, right_values in zip(segment_values, segment_values[1:]):
                boundary_gaps.append(torch.abs(left_values[-1] - right_values[0]))

            if value_target_mode == "stitched_bootstrap":
                flat_values = torch.cat(segment_values)
                flat_rewards = torch.cat(
                    [-kl_coefficient * segment_kl for segment_kl in segment_kls]
                ).clone()
                # The logical task terminates once, not once per compact sibling.
                flat_rewards[-1] += float(scalar_rewards[indices[-1]])
                flat_lambdas = torch.cat(
                    [
                        torch.full_like(values_for_segment, gae_lambda)
                        for values_for_segment, gae_lambda in zip(
                            segment_values, gae_lambdas
                        )
                    ]
                )
                flat_advantages = torch.zeros_like(flat_values)
                next_advantage = torch.zeros(
                    (), dtype=flat_values.dtype, device=flat_values.device
                )
                next_value = torch.zeros(
                    (), dtype=flat_values.dtype, device=flat_values.device
                )
                for token_index in range(flat_values.numel() - 1, -1, -1):
                    delta = (
                        flat_rewards[token_index]
                        + gamma * next_value
                        - flat_values[token_index]
                    )
                    next_advantage = (
                        delta
                        + gamma * flat_lambdas[token_index] * next_advantage
                    )
                    flat_advantages[token_index] = next_advantage
                    next_value = flat_values[token_index]
                group_advantages = list(flat_advantages.split(optimized_counts))
            else:
                group_advantages = []
                for values_for_segment, segment_kl, gae_lambda, correction, index in zip(
                    segment_values,
                    segment_kls,
                    gae_lambdas,
                    corrections,
                    indices,
                ):
                    token_rewards = (-kl_coefficient * segment_kl).clone()
                    token_rewards[-1] += float(scalar_rewards[index])
                    local = torch.zeros_like(values_for_segment)
                    next_advantage = torch.zeros(
                        (),
                        dtype=values_for_segment.dtype,
                        device=values_for_segment.device,
                    )
                    next_value = torch.zeros(
                        (),
                        dtype=values_for_segment.dtype,
                        device=values_for_segment.device,
                    )
                    for token_index in range(values_for_segment.numel() - 1, -1, -1):
                        delta = (
                            token_rewards[token_index]
                            + gamma * next_value
                            - values_for_segment[token_index]
                        )
                        next_advantage = (
                            delta + gamma * gae_lambda * next_advantage
                        )
                        local[token_index] = next_advantage
                        next_value = values_for_segment[token_index]
                    group_advantages.append(local * correction)

            for index, mask, values_for_segment, corrected in zip(
                indices, masks, segment_values, group_advantages
            ):
                segment_returns = corrected + values_for_segment

                full_advantage = torch.zeros_like(full_values[index])
                full_return = torch.zeros_like(full_values[index])
                full_advantage[mask] = corrected
                full_return[mask] = segment_returns
                diagnostic_full_returns[index] = full_return

                if cp_size > 1:
                    output_advantages[index] = slice_log_prob_with_cp(
                        full_advantage, total_lengths[index], response_lengths[index]
                    )
                    output_returns[index] = slice_log_prob_with_cp(
                        full_return, total_lengths[index], response_lengths[index]
                    )
                else:
                    output_advantages[index] = full_advantage
                    output_returns[index] = full_return

    if training_role == "actor" and actor_positive_reward_advantages_only:
        group_enabled = _positive_reward_group_flags(
            groups,
            rollout_data.get("raw_reward"),
            threshold=actor_reward_threshold,
        )
        sample_enabled = [0] * len(output_advantages)
        for indices, enabled in zip(groups, group_enabled):
            for index in indices:
                sample_enabled[index] = int(enabled)
                if not enabled:
                    # Preserve the original policy masks and therefore slime's
                    # loss denominator.  Only the policy-gradient signal is
                    # removed; returns and critic-side advantages stay intact.
                    # With a signed reward this applies to negative as well as
                    # exactly-zero logical trajectories.
                    output_advantages[index] = torch.zeros_like(
                        output_advantages[index]
                    )
        rollout_data["compactionrl_actor_advantage_sample_enabled"] = sample_enabled

    if training_role == "actor" and summary_auxiliary_coefficient > 0.0:
        auxiliary_offsets = build_summary_fidelity_auxiliary_offsets(
            rollout_data.get("metadata"),
            sample_indices,
            coefficient=summary_auxiliary_coefficient,
        )
        auxiliary_token_count = 0
        for index, offset in enumerate(auxiliary_offsets):
            if offset == 0.0:
                continue
            actor_mask = loss_masks[index].to(
                device=output_advantages[index].device,
                dtype=torch.bool,
            )
            output_advantages[index][actor_mask] += offset
            auxiliary_token_count += int(actor_mask.sum().item())
        rollout_data["compactionrl_summary_auxiliary_offsets"] = auxiliary_offsets
        rollout_data["compactionrl_summary_auxiliary_token_count"] = (
            torch.tensor(
                auxiliary_token_count,
                device=output_advantages[0].device,
                dtype=torch.int64,
            )
        )

    if training_role == "actor" and summary_token_credit_coefficient > 0.0:
        token_credit_offsets = build_summary_token_credit_offsets(
            rollout_data.get("metadata"),
            sample_indices,
            loss_masks,
            coefficient=summary_token_credit_coefficient,
        )
        positive_tokens = 0
        negative_tokens = 0
        absolute_credit = 0.0
        for index, offsets in enumerate(token_credit_offsets):
            if not any(offsets):
                continue
            actor_mask = loss_masks[index].to(
                device=output_advantages[index].device,
                dtype=torch.bool,
            )
            offset_tensor = torch.tensor(
                offsets,
                device=output_advantages[index].device,
                dtype=output_advantages[index].dtype,
            )
            output_advantages[index][actor_mask] += offset_tensor[actor_mask]
            enabled_offsets = offset_tensor[actor_mask]
            positive_tokens += int((enabled_offsets > 0).sum().item())
            negative_tokens += int((enabled_offsets < 0).sum().item())
            absolute_credit += float(enabled_offsets.abs().sum().item())
        rollout_data["compactionrl_summary_token_credit_offsets"] = (
            token_credit_offsets
        )
        rollout_data["compactionrl_summary_token_credit_positive_tokens"] = (
            torch.tensor(
                positive_tokens,
                device=output_advantages[0].device,
                dtype=torch.int64,
            )
        )
        rollout_data["compactionrl_summary_token_credit_negative_tokens"] = (
            torch.tensor(
                negative_tokens,
                device=output_advantages[0].device,
                dtype=torch.int64,
            )
        )
        rollout_data["compactionrl_summary_token_credit_absolute_mass"] = (
            torch.tensor(
                absolute_credit,
                device=output_advantages[0].device,
                dtype=output_advantages[0].dtype,
            )
        )

    rollout_data["advantages"] = output_advantages
    rollout_data["returns"] = output_returns
    rollout_data["compactionrl_value_mask_sums"] = [
        int(mask.sum().item()) for mask in value_masks
    ]
    diagnostic_device = full_values[0].device
    diagnostic_dtype = full_values[0].dtype
    if boundary_gaps:
        gap_tensor = torch.stack(boundary_gaps)
        rollout_data["compactionrl_boundary_value_gap_mean"] = gap_tensor.mean()
        rollout_data["compactionrl_boundary_value_gap_max"] = gap_tensor.max()
    else:
        zero = torch.zeros((), device=diagnostic_device, dtype=diagnostic_dtype)
        rollout_data["compactionrl_boundary_value_gap_mean"] = zero
        rollout_data["compactionrl_boundary_value_gap_max"] = zero

    enabled_values = torch.cat(
        [
            full_values[index][
                value_masks[index].to(full_values[index].device, dtype=torch.bool)
            ]
            for index in range(len(values))
        ]
    )
    enabled_returns = torch.cat(
        [
            diagnostic_full_returns[index][
                value_masks[index].to(
                    diagnostic_full_returns[index].device, dtype=torch.bool
                )
            ]
            for index in range(len(values))
        ]
    )
    return_variance = torch.var(enabled_returns, unbiased=False)
    residual_variance = torch.var(enabled_returns - enabled_values, unbiased=False)
    rollout_data["compactionrl_value_explained_variance"] = torch.where(
        return_variance > torch.finfo(return_variance.dtype).eps,
        1.0 - residual_variance / return_variance,
        torch.zeros_like(return_variance),
    )

    if training_role == "critic":
        # slime uses one field for both losses.  Critic and actor receive
        # separate copies of rollout_data, so changing only the critic copy is
        # safe and gives the summary-masked arm a clean value target.
        rollout_data["loss_masks"] = value_masks
        totals = [0] * len(value_masks)
        for indices in groups:
            total = sum(int(value_masks[index].sum().item()) for index in indices)
            for index in indices:
                totals[index] = total
        rollout_data["rollout_mask_sums"] = totals
