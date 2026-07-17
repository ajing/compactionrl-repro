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
"""

from __future__ import annotations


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


def compactionrl_advantages(args, rollout_data) -> None:
    """Populate ``advantages`` and ``returns`` using cross-trajectory GAE.

    Configure with::

        --advantage-estimator ppo
        --custom-advantage-function-path compactionrl.adapters.slime:compactionrl_advantages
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

    output_advantages = [None] * len(values)
    output_returns = [None] * len(values)

    with torch.no_grad():
        for indices in groups:
            optimized_counts = [int(loss_masks[index].sum().item()) for index in indices]
            if any(count <= 0 for count in optimized_counts):
                raise ValueError("every CompactionRL segment must contain an optimized assistant token")

            later_counts = []
            running = 0
            for count in reversed(optimized_counts):
                later_counts.append(running)
                running += count
            later_counts.reverse()

            for index, optimized_count, later_count in zip(
                indices, optimized_counts, later_counts
            ):
                mask = loss_masks[index].to(device=full_values[index].device, dtype=torch.bool)
                segment_values = full_values[index][mask]
                segment_kl = full_kls[index][mask]
                token_rewards = -kl_coefficient * segment_kl
                token_rewards = token_rewards.clone()
                token_rewards[-1] += float(scalar_rewards[index])

                gae_lambda = (
                    _length_adaptive_lambda(optimized_count, alpha)
                    if use_adaptive
                    else float(args.lambd)
                )
                local = torch.zeros_like(segment_values)
                next_advantage = torch.zeros((), dtype=segment_values.dtype, device=segment_values.device)
                next_value = torch.zeros((), dtype=segment_values.dtype, device=segment_values.device)
                for token_index in range(optimized_count - 1, -1, -1):
                    delta = token_rewards[token_index] + gamma * next_value - segment_values[token_index]
                    next_advantage = delta + gamma * gae_lambda * next_advantage
                    local[token_index] = next_advantage
                    next_value = segment_values[token_index]

                corrected = local * ((gamma * gae_lambda) ** later_count)
                segment_returns = corrected + segment_values

                full_advantage = torch.zeros_like(full_values[index])
                full_return = torch.zeros_like(full_values[index])
                full_advantage[mask] = corrected
                full_return[mask] = segment_returns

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

    rollout_data["advantages"] = output_advantages
    rollout_data["returns"] = output_returns
