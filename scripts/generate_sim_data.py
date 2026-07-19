#!/usr/bin/env python3
"""Generate committed deterministic simulation JSONL and a manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from compactionrl.simulation import SimulationConfig, dataset_statistics, generate_dataset, run_oracle


def write_jsonl(path: Path, rows) -> str:
    digest = hashlib.sha256()
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            encoded = json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n"
            handle.write(encoded)
            digest.update(encoded.encode("utf-8"))
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/simulation.json")
    parser.add_argument("--output-dir", default="data/synthetic")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as handle:
        raw_config = json.load(handle)
    config = SimulationConfig.from_mapping(raw_config)
    dataset = generate_dataset(config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "format_version": 1,
        "generator": "scripts/generate_sim_data.py",
        "config": raw_config,
        "splits": {},
    }
    all_ids = set()
    for split, rows in dataset.items():
        for row in rows:
            task_id = row["metadata"]["task_id"]
            if task_id in all_ids:
                raise ValueError(f"task leakage across splits: {task_id}")
            all_ids.add(task_id)
            oracle = run_oracle(row)
            if not oracle.done or oracle.reward != 1.0:
                raise AssertionError(f"oracle failed for {task_id}: {oracle}")
        filename = f"{split}.jsonl"
        sha256 = write_jsonl(output_dir / filename, rows)
        manifest["splits"][split] = {
            "file": filename,
            "sha256": sha256,
            "statistics": dataset_statistics(rows),
        }

    curriculum_rows = [
        row
        for row in dataset["train"]
        if row["metadata"]["task_type"] in {"early_fact", "latest_update"}
        and len(row["metadata"]["events"]) <= 14
    ]
    curriculum_filename = "curriculum_train.jsonl"
    curriculum_sha256 = write_jsonl(output_dir / curriculum_filename, curriculum_rows)
    manifest["curriculum"] = {
        "description": "Phase-1 12-14-record tasks with one exact state value and at least one compaction; ordered_plan and longer horizons are introduced only after nonzero reward.",
        "file": curriculum_filename,
        "sha256": curriculum_sha256,
        "statistics": dataset_statistics(curriculum_rows),
    }

    ordered_plan_rows = [
        row
        for row in dataset["train"]
        if row["metadata"]["task_type"] == "ordered_plan"
    ]
    ordered_plan_filename = "ordered_plan_train.jsonl"
    ordered_plan_sha256 = write_jsonl(
        output_dir / ordered_plan_filename, ordered_plan_rows
    )
    manifest["ordered_plan_train"] = {
        "description": "Train-only ordered-plan rows for grammar-warm-started CompactRL.",
        "file": ordered_plan_filename,
        "sha256": ordered_plan_sha256,
        "statistics": dataset_statistics(ordered_plan_rows),
    }

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest["splits"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
