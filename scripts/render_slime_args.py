#!/usr/bin/env python3
"""Render the algorithm-specific slime CLI delta from a debug preset."""

from __future__ import annotations

import argparse
import json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", nargs="?", default="configs/slime_8gpu_debug.json")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as handle:
        config = json.load(handle)
    hardware = config["hardware"]
    rollout = config["rollout"]
    optimization = config["optimization"]

    rendered = [
        "# Algorithm-specific delta only; add checkpoint, model architecture, data, and cluster arguments.",
        f"--actor-num-nodes 1 --actor-num-gpus-per-node {hardware['actor_gpus']}",
        f"--critic-num-nodes 1 --critic-num-gpus-per-node {hardware['critic_gpus']}",
        f"--rollout-num-gpus {hardware['rollout_gpus']}",
        f"--tensor-model-parallel-size {hardware['tensor_parallel_size']}",
        f"--context-parallel-size {hardware['context_parallel_size']}",
        f"--rollout-batch-size {rollout['rollout_batch_size']}",
        f"--n-samples-per-prompt {rollout['samples_per_prompt']}",
        f"--rollout-max-context-len {rollout['context_budget']}",
        f"--rollout-max-response-len {rollout['max_assistant_response_tokens']}",
        f"--rollout-temperature {rollout['temperature']}",
        f"--rollout-top-p {rollout['top_p']}",
        f"--global-batch-size {optimization['global_batch_size']}",
        "--advantage-estimator ppo",
        "--custom-advantage-function-path compactionrl.adapters.slime:compactionrl_advantages",
        "--calculate-per-token-loss",
        f"--lr {optimization['actor_learning_rate']}",
        f"--critic-lr {optimization['critic_learning_rate']}",
        f"--num-critic-only-steps {optimization['critic_pretraining_steps']}",
        f"--gamma {optimization['gamma']}",
        f"--eps-clip {optimization['ppo_clip_low']}",
        f"--eps-clip-high {optimization['ppo_clip_high']}",
        f"--value-clip {optimization['value_clip']}",
        f"--kl-coef {optimization['kl_coefficient']}",
        f"--entropy-coef {optimization['entropy_coefficient']}",
    ]
    separator = " \\" + "\n  "
    print(separator.join(rendered))


if __name__ == "__main__":
    main()
