#!/usr/bin/env python3
"""Validate and summarize generated simulation JSONL files."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from compactionrl.simulation import dataset_statistics, load_jsonl, run_oracle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", nargs="?", default="data/synthetic")
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    with (data_dir / "manifest.json").open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    summary = {}
    seen = set()
    for split in ("train", "dev", "test"):
        path = data_dir / f"{split}.jsonl"
        expected_hash = manifest["splits"][split]["sha256"]
        actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise ValueError(f"hash mismatch for {path}: {actual_hash} != {expected_hash}")
        rows = load_jsonl(str(path))
        for row in rows:
            task_id = row["metadata"]["task_id"]
            if task_id in seen:
                raise ValueError(f"task leakage across splits: {task_id}")
            seen.add(task_id)
            result = run_oracle(row)
            if result.reward != 1.0:
                raise AssertionError(f"oracle failed for {task_id}")
        summary[split] = dataset_statistics(rows)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
