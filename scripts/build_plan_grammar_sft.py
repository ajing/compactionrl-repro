#!/usr/bin/env python3
"""Build a train-only action/terminal grammar warm-start for ordered plans."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

from compactionrl.simulation import canonical_json, load_jsonl
from integrations.slime.rollout import action_instruction


END_OBSERVATION = "END. Return the requested JSON object now."


def observation_message(observation: str, answer: dict[str, Any]) -> str:
    instruction = action_instruction(
        observation,
        answer,
        plan_example_hint=True,
    )
    return (
        f"<environment>{observation}</environment>\n"
        f"<action_instruction>{instruction}</action_instruction>"
    )


def build_messages(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    metadata = row["metadata"]
    if metadata["split"] != "train":
        raise ValueError("grammar SFT may only use the train split")
    if metadata["task_type"] != "ordered_plan":
        raise ValueError("grammar SFT accepts only ordered_plan tasks")

    answer = dict(metadata["answer"])
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": str(row["prompt"])},
        {"role": "assistant", "content": "next", "step_loss_mask": 1},
    ]
    for event in metadata["events"]:
        messages.extend(
            [
                {
                    "role": "user",
                    "content": observation_message(str(event["text"]), answer),
                },
                {"role": "assistant", "content": "next", "step_loss_mask": 1},
            ]
        )
    terminal_prompt = observation_message(END_OBSERVATION, answer)
    if canonical_json(answer) in terminal_prompt:
        raise ValueError("terminal instruction leaked the current task answer")
    messages.extend(
        [
            {"role": "user", "content": terminal_prompt},
            {
                "role": "assistant",
                "content": canonical_json(answer),
                "step_loss_mask": 1,
            },
        ]
    )
    return messages


def build_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = [row for row in rows if row["metadata"]["task_type"] == "ordered_plan"]
    return [
        {
            "messages": build_messages(row),
            "metadata": {
                "source_task_id": row["metadata"]["task_id"],
                "source_split": row["metadata"]["split"],
                "task_type": "ordered_plan",
                "supervision": "action_protocol_and_terminal_plan_json",
            },
        }
        for row in selected
    ]


def write_jsonl(path: Path, rows: list[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")))
            handle.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--sft-output", required=True, type=Path)
    parser.add_argument("--rl-output", required=True, type=Path)
    args = parser.parse_args()

    source_rows = load_jsonl(str(args.source))
    plan_rows = [row for row in source_rows if row["metadata"]["task_type"] == "ordered_plan"]
    if not plan_rows:
        raise ValueError("source contains no ordered_plan training rows")
    if any(row["metadata"]["split"] != "train" for row in plan_rows):
        raise ValueError("source includes non-train ordered_plan rows")

    sft_rows = build_rows(source_rows)
    write_jsonl(args.sft_output, sft_rows)
    write_jsonl(args.rl_output, plan_rows)
    print(
        json.dumps(
            {
                "source": str(args.source),
                "sft_output": str(args.sft_output),
                "rl_output": str(args.rl_output),
                "ordered_plan_rows": len(plan_rows),
                "trained_assistant_turns_per_row": "all",
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
