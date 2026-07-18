#!/usr/bin/env python3
"""Summarize logical-task reward and compaction rates across slime updates."""

from __future__ import annotations

import argparse
from collections import defaultdict
import glob
import json
from pathlib import Path

from scripts.audit_slime_e2e import load_artifact


def summarize_rollout(path: str) -> dict:
    artifact = load_artifact(path)
    groups = defaultdict(list)
    for sample in artifact.get("samples", []):
        if sample.get("status") not in {"completed", "truncated"}:
            continue
        groups[int(sample["rollout_id"])].append(sample)
    positive = 0
    compact = 0
    positive_compact = 0
    summary_segments = 0
    for samples in groups.values():
        reward = max(float(sample.get("reward") or 0.0) for sample in samples)
        metadata = [sample.get("metadata") or {} for sample in samples]
        is_compact = any(int(item.get("compactionrl_compactions_used", 0)) > 0 for item in metadata)
        positive += int(reward > 0)
        compact += int(is_compact)
        positive_compact += int(reward > 0 and is_compact)
        summary_segments += sum(
            (sample.get("metadata") or {}).get("compactionrl_segment_kind") == "summary"
            for sample in samples
        )
    total = len(groups)
    update = int(Path(path).stem.split("_")[-1])
    return {
        "update": update,
        "logical_rollouts": total,
        "positive_logical_rollouts": positive,
        "exact_match_rate": positive / total if total else None,
        "compact_logical_rollouts": compact,
        "positive_compact_logical_rollouts": positive_compact,
        "summary_training_segments": summary_segments,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout-glob", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    curve = sorted(
        (summarize_rollout(path) for path in glob.glob(args.rollout_glob)),
        key=lambda item: item["update"],
    )
    payload = {
        "schema_version": 1,
        "arm": args.arm,
        "updates": len(curve),
        "curve": curve,
        "mean_exact_match": (
            sum(item["exact_match_rate"] for item in curve) / len(curve) if curve else None
        ),
        "total_positive_logical_rollouts": sum(
            item["positive_logical_rollouts"] for item in curve
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
