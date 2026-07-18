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
from integrations.slime.rollout import (
    extract_command,
    format_observation_turn,
    format_summary_turn,
    reconstruct_prompt_ids,
)


SUMMARY_INSTRUCTION = (
    "Create a compact continuation summary. Preserve the requested output keys and "
    "exact authoritative values seen so far. Do not invent values. Return only the "
    "summary. This is a summary request, not a console action: do not reply with next."
)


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
    summary_traces = []
    compacted_traces = []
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

        # Isolate the base model's summary behavior at the first realistic
        # compaction boundary. Console actions are injected deterministically so
        # this probe does not confound summary extraction with command sampling.
        summary_env = SyntheticMemoryEnv(row)
        encoded_summary_prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": summary_env.reset()}],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        summary_ids = (
            encoded_summary_prompt["input_ids"]
            if hasattr(encoded_summary_prompt, "keys")
            else encoded_summary_prompt
        ).to(model.device)
        target_boundary = min(
            len(summary_env.events),
            max(row["metadata"]["relevant_event_indices"]) + 3,
        )
        for observed_index in range(target_boundary):
            result = summary_env.step("next")
            if observed_index + 1 == target_boundary:
                answer_keys = ", ".join(json.dumps(key) for key in summary_env.answer)
                instruction = (
                    SUMMARY_INSTRUCTION
                    + f" The only answer key(s) are: {answer_keys}. You have observed "
                    + f"{summary_env.cursor} records. Your first output token must not begin the word next."
                )
                turn = "next" + format_summary_turn(result.observation, instruction)
            else:
                turn = "next" + format_observation_turn(result.observation, summary_env.answer)
            turn_ids = tokenizer.encode(turn, add_special_tokens=False, return_tensors="pt").to(model.device)
            summary_ids = torch.cat([summary_ids, turn_ids], dim=1)
        with torch.inference_mode():
            summary_output_ids = model.generate(
                summary_ids,
                max_new_tokens=128,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        summary = tokenizer.decode(
            summary_output_ids[0, summary_ids.shape[1] :],
            skip_special_tokens=True,
        ).strip()
        retained_exact_state = all(str(value) in summary for value in summary_env.answer.values())
        summary_traces.append(
            {
                "task_id": row["metadata"]["task_id"],
                "observed_records": target_boundary,
                "summary": summary,
                "retained_exact_state": retained_exact_state,
                "replied_next": summary.lower().startswith("next"),
            }
        )

        compact_env = SyntheticMemoryEnv(row)
        encoded_compact_prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": compact_env.reset()}],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        original_ids = (
            encoded_compact_prompt["input_ids"]
            if hasattr(encoded_compact_prompt, "keys")
            else encoded_compact_prompt
        )[0].tolist()
        current_ids = torch.tensor([original_ids], device=model.device)
        atomic_steps = []
        compactions_used = 0
        compact_reward = 0.0
        compact_summaries = []
        compact_status = "max_turns"
        for _ in range(40):
            available = 1024 - current_ids.shape[1]
            if available <= 0:
                compact_status = "context_exhausted"
                break
            with torch.inference_mode():
                compact_output_ids = model.generate(
                    current_ids,
                    max_new_tokens=min(48, available),
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                    stopping_criteria=StoppingCriteriaList([]) if compact_env.end_observed else stopping,
                )
            compact_generated = compact_output_ids[0, current_ids.shape[1] :]
            if compact_generated.numel() and compact_generated[-1].item() == tokenizer.eos_token_id:
                compact_generated = compact_generated[:-1]
            command = extract_command(tokenizer.decode(compact_generated, skip_special_tokens=True))
            result = compact_env.step(command)
            observation_text = format_observation_turn(result.observation, compact_env.answer)
            observation_ids = tokenizer.encode(observation_text, add_special_tokens=False)
            step_ids = compact_generated.tolist() + observation_ids
            atomic_steps.append(step_ids)
            current_ids = torch.tensor(
                [current_ids[0].tolist() + step_ids],
                device=model.device,
            )
            if result.done:
                compact_reward = float(result.reward)
                compact_status = result.reason
                break
            if 1024 - current_ids.shape[1] >= 256 or compactions_used >= 3:
                continue
            answer_keys = ", ".join(json.dumps(key) for key in compact_env.answer)
            instruction = (
                SUMMARY_INSTRUCTION
                + f" The only answer key(s) are: {answer_keys}. You have observed "
                + f"{compact_env.cursor} records. Preserve exact authoritative values seen so far. "
                + "Your first output token must not begin the word next."
            )
            summary_prefix = current_ids[0].tolist()[: -len(observation_ids)]
            summary_prompt = summary_prefix + tokenizer.encode(
                format_summary_turn(result.observation, instruction),
                add_special_tokens=False,
            )
            summary_available = 1024 - len(summary_prompt)
            if summary_available <= 0:
                compact_status = "summary_prompt_exhausted"
                break
            with torch.inference_mode():
                compact_summary_output = model.generate(
                    torch.tensor([summary_prompt], device=model.device),
                    max_new_tokens=min(128, summary_available),
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            compact_summary_ids = compact_summary_output[0, len(summary_prompt) :]
            compact_summary = tokenizer.decode(compact_summary_ids, skip_special_tokens=True).strip()
            compact_summaries.append(compact_summary)
            resume_text = (
                "\nContinue the original sequential-records task from this compacted state. "
                f"The compacted state is: {compact_summary} Follow the next action_instruction "
                "exactly and output only one command line.\n"
            )
            reconstructed_ids, _ = reconstruct_prompt_ids(
                original_prompt_ids=original_ids,
                resume_ids=tokenizer.encode(resume_text, add_special_tokens=False),
                atomic_steps=atomic_steps,
                keep_recent_steps=2,
                context_budget=1024,
            )
            current_ids = torch.tensor([reconstructed_ids], device=model.device)
            compactions_used += 1
        compacted_traces.append(
            {
                "task_id": row["metadata"]["task_id"],
                "reward": compact_reward,
                "status": compact_status,
                "compactions_used": compactions_used,
                "summaries": compact_summaries,
            }
        )

    positive_rewards = sum(trace["reward"] > 0 for trace in traces)
    valid_command_rate = valid_commands / total_commands if total_commands else 0.0
    exact_summary_count = sum(trace["retained_exact_state"] for trace in summary_traces)
    compacted_positive_rewards = sum(trace["reward"] > 0 for trace in compacted_traces)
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
        "exact_summary_count": exact_summary_count,
        "summary_probe_count": len(summary_traces),
        "summary_passed": exact_summary_count >= 1,
        "compacted_positive_rewards": compacted_positive_rewards,
        "compacted_probe_count": len(compacted_traces),
        "compacted_traces": compacted_traces,
        "passed": (
            valid_command_rate >= 0.5
            and positive_rewards >= 1
            and exact_summary_count >= 1
            and compacted_positive_rewards >= 1
        ),
        "traces": traces,
        "summary_traces": summary_traces,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
