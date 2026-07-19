#!/usr/bin/env python3
"""Measure milestone preservation and degeneration in readable rollout traces."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import re
from pathlib import Path
from statistics import mean
from typing import Any


PLAN_TOKEN = re.compile(r"\b(?:prepare|migrate|verify)-\d+\b")


def analyze(trace: dict[str, Any]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for group in trace["groups"]:
        prior_text: list[str] = []
        for segment in group["segments"]:
            if segment["kind"] != "summary":
                prior_text.extend((segment.get("prompt_tail", ""), segment.get("response", "")))
                continue
            label = json.loads(segment["label"])
            milestones = str(label["plan"]).split(">")
            context = "\n".join(prior_text)
            response = str(segment.get("response", ""))
            seen = [milestone for milestone in milestones if milestone in context]
            preserved = [milestone for milestone in seen if milestone in response]
            plan_tokens = PLAN_TOKEN.findall(response)
            counts = Counter(plan_tokens)
            invented = [token for token in plan_tokens if token not in milestones]
            repeated = {token: count for token, count in counts.items() if count > 1}
            stripped = response.lstrip().lower()
            rows.append(
                {
                    "task_id": segment["task_id"],
                    "reward": float(segment["reward"]),
                    "segment_order": segment["segment_order"],
                    "response_tokens": int(segment["response_length"]),
                    "seen_milestones": seen,
                    "preserved_milestones": preserved,
                    "milestone_recall": len(preserved) / len(seen) if seen else 1.0,
                    "preserves_all_seen": len(preserved) == len(seen),
                    "plan_tokens": plan_tokens,
                    "invented_plan_tokens": invented,
                    "repeated_plan_tokens": repeated,
                    "starts_with_next": stripped.startswith("next"),
                    "contains_next_line": any(line.strip().lower() == "next" for line in response.splitlines()),
                }
            )
            prior_text.extend((segment.get("prompt_tail", ""), response))

    expected = sum(len(row["seen_milestones"]) for row in rows)
    preserved = sum(len(row["preserved_milestones"]) for row in rows)

    def subset(reward: float) -> dict[str, Any]:
        selected = [row for row in rows if row["reward"] == reward]
        return {
            "summaries": len(selected),
            "mean_response_tokens": mean(row["response_tokens"] for row in selected) if selected else None,
            "mean_milestone_recall": mean(row["milestone_recall"] for row in selected) if selected else None,
            "all_seen_preserved_rate": mean(row["preserves_all_seen"] for row in selected) if selected else None,
            "invented_plan_token_rate": mean(bool(row["invented_plan_tokens"]) for row in selected) if selected else None,
            "repeated_plan_token_rate": mean(bool(row["repeated_plan_tokens"]) for row in selected) if selected else None,
        }

    return {
        "schema_version": 1,
        "logical_rollouts": len(trace["groups"]),
        "summaries": len(rows),
        "mean_response_tokens": mean(row["response_tokens"] for row in rows) if rows else None,
        "micro_milestone_recall": preserved / expected if expected else None,
        "all_seen_preserved_rate": mean(row["preserves_all_seen"] for row in rows) if rows else None,
        "invented_plan_token_rate": mean(bool(row["invented_plan_tokens"]) for row in rows) if rows else None,
        "repeated_plan_token_rate": mean(bool(row["repeated_plan_tokens"]) for row in rows) if rows else None,
        "starts_with_next_rate": mean(row["starts_with_next"] for row in rows) if rows else None,
        "contains_next_line_rate": mean(row["contains_next_line"] for row in rows) if rows else None,
        "by_outcome": {"correct": subset(1.0), "incorrect": subset(0.0)},
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(json.loads(args.trace.read_text(encoding="utf-8")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
