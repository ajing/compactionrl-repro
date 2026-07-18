#!/usr/bin/env python3
"""Run a cheap Qwen command-protocol probe without starting slime/Ray."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

from compactionrl.simulation import SyntheticMemoryEnv
from integrations.slime.rollout import extract_command, format_observation_turn


class StopOnTokenSequence(StoppingCriteria):
    def __init__(self, token_ids) -> None:
        self.token_ids = list(token_ids)

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        return (
            input_ids.shape[1] >= len(self.token_ids)
            and input_ids[0, -len(self.token_ids) :].tolist() == self.token_ids
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-tasks", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
    ).cuda().eval()
    newline_ids = tokenizer.encode("\n", add_special_tokens=False)
    stopping = StoppingCriteriaList([StopOnTokenSequence(newline_ids)])
    rows = []
    with open(args.data, "r", encoding="utf-8") as handle:
        for line in handle:
            if len(rows) >= args.num_tasks:
                break
            rows.append(json.loads(line))

    traces = []
    total_commands = 0
    valid_commands = 0
    for row in rows:
        env = SyntheticMemoryEnv(row)
        encoded_prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": env.reset()}],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        input_ids = (
            encoded_prompt["input_ids"]
            if hasattr(encoded_prompt, "keys")
            else encoded_prompt
        ).to(model.device)
        steps = []
        reward = 0.0
        for _ in range(40):
            with torch.inference_mode():
                output_ids = model.generate(
                    input_ids,
                    max_new_tokens=48,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                    stopping_criteria=StoppingCriteriaList([]) if env.end_observed else stopping,
                )
            generated_ids = output_ids[0, input_ids.shape[1] :]
            command = extract_command(tokenizer.decode(generated_ids, skip_special_tokens=True))
            result = env.step(command)
            valid = command == "next" or command.startswith("submit ") or command.startswith("{")
            total_commands += 1
            valid_commands += int(valid)
            steps.append(
                {
                    "command": command,
                    "valid_command": valid,
                    "reason": result.reason,
                    "reward": result.reward,
                }
            )
            observation = format_observation_turn(result.observation, env.answer)
            observation_ids = tokenizer.encode(
                observation,
                add_special_tokens=False,
                return_tensors="pt",
            ).to(model.device)
            continuation_ids = generated_ids
            if continuation_ids.numel() and continuation_ids[-1].item() == tokenizer.eos_token_id:
                continuation_ids = continuation_ids[:-1]
            input_ids = torch.cat(
                [input_ids, continuation_ids.unsqueeze(0), observation_ids],
                dim=1,
            )
            if result.done:
                reward = float(result.reward)
                break
        traces.append(
            {
                "task_id": row["metadata"]["task_id"],
                "task_type": row["metadata"]["task_type"],
                "reward": reward,
                "steps": steps,
            }
        )

    positive_rewards = sum(trace["reward"] > 0 for trace in traces)
    valid_command_rate = valid_commands / total_commands if total_commands else 0.0
    payload = {
        "schema_version": 1,
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "modal_task_id": os.environ.get("MODAL_TASK_ID"),
        "num_tasks": len(traces),
        "total_commands": total_commands,
        "valid_commands": valid_commands,
        "valid_command_rate": valid_command_rate,
        "positive_rewards": positive_rewards,
        "passed": valid_command_rate >= 0.5 and positive_rewards >= 1,
        "traces": traces,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
