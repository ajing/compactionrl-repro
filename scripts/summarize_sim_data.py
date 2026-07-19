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
    rows_by_split = {}
    for split in ("train", "dev", "test"):
        path = data_dir / f"{split}.jsonl"
        expected_hash = manifest["splits"][split]["sha256"]
        actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise ValueError(f"hash mismatch for {path}: {actual_hash} != {expected_hash}")
        rows = load_jsonl(str(path))
        rows_by_split[split] = rows
        for row in rows:
            task_id = row["metadata"]["task_id"]
            if task_id in seen:
                raise ValueError(f"task leakage across splits: {task_id}")
            seen.add(task_id)
            result = run_oracle(row)
            if result.reward != 1.0:
                raise AssertionError(f"oracle failed for {task_id}")
        summary[split] = dataset_statistics(rows)
    ordered_plan = manifest.get("ordered_plan_train")
    if ordered_plan:
        ordered_plan_path = data_dir / ordered_plan["file"]
        ordered_plan_hash = hashlib.sha256(ordered_plan_path.read_bytes()).hexdigest()
        if ordered_plan_hash != ordered_plan["sha256"]:
            raise ValueError(
                f"hash mismatch for {ordered_plan_path}: "
                f"{ordered_plan_hash} != {ordered_plan['sha256']}"
            )
        ordered_rows = load_jsonl(str(ordered_plan_path))
        if any(
            row["metadata"]["split"] != "train"
            or row["metadata"]["task_type"] != "ordered_plan"
            for row in ordered_rows
        ):
            raise ValueError("ordered_plan_train contains non-train or non-plan rows")
        expected_ordered_ids = {
            row["metadata"]["task_id"]
            for row in rows_by_split["train"]
            if row["metadata"]["task_type"] == "ordered_plan"
        }
        actual_ordered_ids = {
            row["metadata"]["task_id"] for row in ordered_rows
        }
        if actual_ordered_ids != expected_ordered_ids:
            raise ValueError("ordered_plan_train is not the exact train projection")
        summary["ordered_plan_train"] = dataset_statistics(ordered_rows)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
