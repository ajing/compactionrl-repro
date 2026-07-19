#!/usr/bin/env python3
"""Torch smoke test for separate actor/critic masks and value target modes."""

from __future__ import annotations

import json
from types import SimpleNamespace

import torch
from megatron.core import mpu

from compactionrl.adapters.slime import compactionrl_advantages


def payload() -> dict:
    return {
        "values": [
            torch.tensor([0.1, 0.0, 0.2]),
            torch.tensor([0.3, 0.4]),
            torch.tensor([0.2, 0.0, 0.1]),
        ],
        "rewards": [1.0, 1.0, 1.0],
        "raw_reward": [1.0, 1.0, 1.0],
        "loss_masks": [
            torch.tensor([1, 0, 1]),
            torch.tensor([0, 0]),
            torch.tensor([1, 0, 1]),
        ],
        "rollout_ids": [7, 7, 7],
        "sample_indices": [7000, 7001, 7002],
        "rollout_mask_sums": [4, 4, 4],
        "total_lengths": [6, 4, 6],
        "response_lengths": [3, 2, 3],
        "kl": [torch.zeros(3), torch.zeros(2), torch.zeros(3)],
    }


def args(
    role: str,
    mode: str = "reported_local",
    *,
    positive_advantages_only: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        gamma=1.0,
        lambd=0.5,
        kl_coef=0.0,
        compactionrl_length_adaptive_lambda=False,
        compactionrl_alpha=1.5,
        compactionrl_training_role=role,
        compactionrl_value_train_summaries=True,
        compactionrl_value_target_mode=mode,
        compactionrl_actor_positive_reward_advantages_only=(
            positive_advantages_only
        ),
        compactionrl_cross_correction_mode=(
            "tokenwise_lambda" if mode == "stitched_bootstrap" else "source_lambda"
        ),
    )


def mixed_reward_payload() -> dict:
    zero = payload()
    positive = payload()
    merged = {key: zero[key] + positive[key] for key in zero}
    merged["rewards"] = [0.0] * 3 + [1.0] * 3
    # Match live slime's sparse terminal raw-reward layout.  The positive
    # logical trajectory is classified from the group aggregate, not by
    # requiring every compact sibling to repeat the verifier reward.
    merged["raw_reward"] = [0.0] * 3 + [0.0, 0.0, 1.0]
    merged["rollout_ids"] = [7, 7, 7, 8, 8, 8]
    merged["sample_indices"] = [7000, 7001, 7002, 8000, 8001, 8002]
    return merged


def main() -> None:
    original_cp = mpu.get_context_parallel_world_size
    original_dp = mpu.get_data_parallel_world_size
    mpu.get_context_parallel_world_size = lambda: 1
    mpu.get_data_parallel_world_size = lambda with_context_parallel=False: 1
    try:
        actor = payload()
        compactionrl_advantages(args("actor"), actor)
        assert actor["loss_masks"][1].tolist() == [0, 0]
        assert any(abs(float(value)) > 0 for value in actor["advantages"][1])
        assert actor["compactionrl_value_mask_sums"] == [2, 2, 2]

        critic = payload()
        compactionrl_advantages(args("critic"), critic)
        assert critic["loss_masks"][1].tolist() == [1, 1]
        assert critic["rollout_mask_sums"] == [6, 6, 6]

        stitched = payload()
        compactionrl_advantages(args("actor", "stitched_bootstrap"), stitched)
        assert stitched["loss_masks"][1].tolist() == [0, 0]
        assert not torch.allclose(actor["returns"][0], stitched["returns"][0])

        unmasked = mixed_reward_payload()
        compactionrl_advantages(args("actor"), unmasked)
        masked = mixed_reward_payload()
        compactionrl_advantages(
            args("actor", positive_advantages_only=True), masked
        )
        assert all(torch.count_nonzero(value) == 0 for value in masked["advantages"][:3])
        assert any(torch.count_nonzero(value) > 0 for value in masked["advantages"][3:])
        assert masked["compactionrl_actor_advantage_sample_enabled"] == [0, 0, 0, 1, 1, 1]
        assert all(
            torch.allclose(before, after)
            for before, after in zip(unmasked["returns"], masked["returns"])
        )

        critic_mask_control = mixed_reward_payload()
        compactionrl_advantages(
            args("critic", positive_advantages_only=True), critic_mask_control
        )
        assert any(
            torch.count_nonzero(value) > 0
            for value in critic_mask_control["advantages"][:3]
        )
    finally:
        mpu.get_context_parallel_world_size = original_cp
        mpu.get_data_parallel_world_size = original_dp

    print(
        json.dumps(
            {
                "passed": True,
                "actor_summary_mask": actor["loss_masks"][1].tolist(),
                "critic_summary_mask": critic["loss_masks"][1].tolist(),
                "value_mask_sums": actor["compactionrl_value_mask_sums"],
                "critic_rollout_mask_sums": critic["rollout_mask_sums"],
                "boundary_gap_mean": float(
                    actor["compactionrl_boundary_value_gap_mean"]
                ),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
