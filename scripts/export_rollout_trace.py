#!/usr/bin/env python3
"""Export human-readable segment traces from a slime rollout dump."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

from scripts.audit_slime_e2e import load_artifact


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout-dump", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact = load_artifact(args.rollout_dump)
    groups = defaultdict(list)
    for sample in artifact.get("samples", []):
        metadata = sample.get("metadata") or {}
        rollout_id = int(sample.get("rollout_id"))
        groups[rollout_id].append(
            {
                "index": int(sample.get("index")),
                "status": sample.get("status"),
                "reward": sample.get("reward"),
                "kind": metadata.get("compactionrl_segment_kind"),
                "segment_order": metadata.get("compactionrl_segment_order"),
                "task_id": metadata.get("task_id"),
                "task_type": metadata.get("task_type"),
                "label": sample.get("label"),
                "response_length": sample.get("response_length"),
                "response": sample.get("response"),
                "prompt_tail": str(sample.get("prompt") or "")[-1600:],
                "kept_recent_steps": metadata.get("compactionrl_kept_recent_steps"),
                "dropped_steps": metadata.get("compactionrl_dropped_steps"),
                "compactions_used": metadata.get("compactionrl_compactions_used"),
            }
        )
    output = {
        "rollout_id": artifact.get("rollout_id"),
        "groups": [
            {
                "logical_rollout_id": rollout_id,
                "segments": sorted(segments, key=lambda item: item["index"]),
            }
            for rollout_id, segments in sorted(groups.items())
        ],
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
