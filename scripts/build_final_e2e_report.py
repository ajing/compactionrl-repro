#!/usr/bin/env python3
"""Build the publication report only when every CompactionRL evidence gate passes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"required evidence is missing: {path}")
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"evidence must be a JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def collect_evidence(root: Path) -> dict[str, Any]:
    root = root.resolve()
    paths = {
        "long_horizon": root / "results" / "long_horizon_memory_chain.json",
        "image_inspection": root / "results" / "modal" / "image_inspection.json",
        "slime_compatibility": root / "results" / "slime_compatibility.json",
        "latest_run": root / "results" / "modal" / "latest_run.json",
    }
    long_horizon = _read_json(paths["long_horizon"])
    image_inspection = _read_json(paths["image_inspection"])
    slime_compatibility = _read_json(paths["slime_compatibility"])
    latest_run = _read_json(paths["latest_run"])

    run_id = str(latest_run.get("run_id", ""))
    _assert(run_id and Path(run_id).name == run_id, f"invalid run_id in {paths['latest_run']}")
    run_dir = root / "results" / "modal" / "runs" / run_id
    paths.update(
        {
            "run_manifest": run_dir / "run_manifest.json",
            "run_status": run_dir / "status.json",
            "e2e_audit": run_dir / "e2e_audit.json",
            "train_log": run_dir / "train.log",
        }
    )
    run_manifest = _read_json(paths["run_manifest"])
    run_status = _read_json(paths["run_status"])
    e2e_audit = _read_json(paths["e2e_audit"])
    _assert(paths["train_log"].is_file(), f"required evidence is missing: {paths['train_log']}")

    _assert(bool(long_horizon.get("success_gate", {}).get("passed")), "long-horizon success gate failed")
    _assert(bool(image_inspection.get("passed")), "official slime image inspection failed")
    _assert(bool(slime_compatibility.get("passed")), "pinned slime compatibility failed")
    _assert(bool(run_status.get("passed")), "live slime GPU run failed")
    _assert(bool(e2e_audit.get("passed")), "live slime E2E artifact audit failed")

    ids = {
        str(latest_run.get("run_id")),
        str(run_manifest.get("run_id")),
        str(run_status.get("run_id")),
    }
    _assert(ids == {run_id}, f"run identifiers disagree: {sorted(ids)}")
    source_commits = {
        str(latest_run.get("source_commit")),
        str(run_manifest.get("source_commit")),
        str(run_status.get("source_commit")),
    }
    _assert(len(source_commits) == 1 and "unknown" not in source_commits, "source commit is missing or inconsistent")
    source_commit = next(iter(source_commits))
    _assert(len(source_commit) == 40, f"source commit is not a full git SHA: {source_commit!r}")

    slime_commits = {
        str(run_manifest.get("slime_commit")),
        str(run_status.get("slime_commit")),
        str(slime_compatibility.get("expected_commit")),
        str(slime_compatibility.get("actual_commit")),
    }
    _assert(len(slime_commits) == 1, f"slime commits disagree: {sorted(slime_commits)}")
    slime_commit = next(iter(slime_commits))

    gpu_inventory = run_manifest.get("gpu_inventory") or []
    _assert(len(gpu_inventory) == 4, f"expected four live GPUs, found {len(gpu_inventory)}")
    environment = run_manifest.get("environment") or {}
    _assert(str(environment.get("TOTAL_GPUS")) == "4", "run manifest does not describe four GPUs")
    _assert(float(run_status.get("elapsed_seconds", 0.0)) > 0.0, "live run elapsed time is missing")

    audit_summary = e2e_audit.get("summary") or {}
    _assert(int(audit_summary.get("compact_logical_rollouts", 0)) > 0, "no live compact rollout was audited")
    _assert(int(audit_summary.get("audited_train_groups", 0)) > 0, "no live train group was audited")
    _assert(any(value > 0 for value in audit_summary.get("actor_grad_norms", [])), "actor gradient was not positive")
    _assert(any(value > 0 for value in audit_summary.get("critic_grad_norms", [])), "critic gradient was not positive")
    _assert(int(audit_summary.get("checkpoint_file_count", 0)) > 0, "no post-update checkpoint files were found")
    _assert(float(audit_summary.get("max_advantage_error", 1.0)) <= 5e-5, "advantage parity error exceeds tolerance")
    _assert(float(audit_summary.get("max_return_error", 1.0)) <= 5e-5, "return parity error exceeds tolerance")
    inventory = e2e_audit.get("artifact_inventory") or {}
    records = [inventory.get("rollout_dump"), inventory.get("train_dump")]
    records.extend(inventory.get("grad_norms") or [])
    records.extend(inventory.get("checkpoint_trackers") or [])
    _assert(all(isinstance(record, dict) for record in records), "remote artifact inventory is incomplete")
    _assert(len(inventory.get("grad_norms") or []) >= 2, "remote gradient artifact inventory is incomplete")
    _assert(bool(inventory.get("checkpoint_trackers")), "remote checkpoint tracker inventory is empty")
    _assert(
        all(
            len(str(record.get("sha256", ""))) == 64 and int(record.get("size_bytes", 0)) > 0
            for record in records
        ),
        "remote artifact hashes or sizes are invalid",
    )
    _assert(
        int((inventory.get("checkpoint_tree") or {}).get("file_count", 0))
        == int(audit_summary.get("checkpoint_file_count", -1)),
        "checkpoint inventory count disagrees with the E2E audit",
    )

    artifact_hashes = {
        name: {"path": str(path.relative_to(root)), "sha256": _sha256(path)}
        for name, path in paths.items()
    }
    return {
        "schema_version": 1,
        "passed": True,
        "run_id": run_id,
        "source_commit": source_commit,
        "slime_commit": slime_commit,
        "model": run_manifest.get("model"),
        "gpu_inventory": gpu_inventory,
        "live_run": {
            "modal_task_id": run_status.get("modal_task_id"),
            "elapsed_seconds": run_status.get("elapsed_seconds"),
            "completed_at": run_status.get("completed_at"),
            "summary": audit_summary,
            "remote_artifact_inventory": inventory,
        },
        "long_horizon": {
            "claim_boundary": long_horizon.get("claim_boundary"),
            "horizon_steps": long_horizon["config"]["horizon_steps"],
            "compaction_steps": long_horizon["config"]["compaction_steps"],
            "seeds": long_horizon["config"]["seeds"],
            "joint_mean_accuracy": long_horizon["aggregate"]["joint_compaction_rl"]["mean_accuracy"],
            "joint_min_accuracy": long_horizon["aggregate"]["joint_compaction_rl"]["min_accuracy"],
            "frozen_mean_accuracy": long_horizon["aggregate"]["frozen_summary"]["mean_accuracy"],
            "joint_minus_frozen_delta": long_horizon["joint_minus_frozen_mean_delta"],
            "success_gate": long_horizon["success_gate"],
        },
        "artifact_hashes": artifact_hashes,
        "claim_boundary": (
            "The discrete multi-seed experiment demonstrates long-horizon causal learning. "
            "The live Qwen/slime run demonstrates integration, gradients, checkpointing, and "
            "numerical correctness for one update; it does not reproduce GLM-5.2 benchmark gains."
        ),
    }


def render_markdown(report: Mapping[str, Any]) -> str:
    long_horizon = report["long_horizon"]
    live = report["live_run"]
    summary = live["summary"]
    gpu_lines = "<br>".join(str(line) for line in report["gpu_inventory"])
    return f"""# CompactionRL reproduction: final E2E report

## Result

**PASS.** The controlled long-horizon experiment and the live pinned-slime
one-update integration both passed their independent gates.

| Evidence layer | Result |
| --- | --- |
| 96-step causal experiment | {100 * long_horizon['joint_mean_accuracy']:.2f}% joint vs {100 * long_horizon['frozen_mean_accuracy']:.2f}% frozen |
| Minimum joint seed | {100 * long_horizon['joint_min_accuracy']:.2f}% |
| Joint minus frozen | {100 * long_horizon['joint_minus_frozen_delta']:.2f} percentage points |
| Live compact logical rollouts | {summary['compact_logical_rollouts']} |
| Live trainable samples | {summary['trainable_samples']} |
| Positive trainable segment rewards | {summary['positive_reward_samples']} / {summary['reward_sample_count']} |
| Live train groups independently audited | {summary['audited_train_groups']} |
| Maximum advantage parity error | {summary['max_advantage_error']:.3g} |
| Maximum return parity error | {summary['max_return_error']:.3g} |
| Actor gradient norms | {summary['actor_grad_norms']} |
| Critic gradient norms | {summary['critic_grad_norms']} |
| Post-update checkpoint files | {summary['checkpoint_file_count']} |

## Reproducibility identity

- Reproduction commit: `{report['source_commit']}`
- slime commit: `{report['slime_commit']}`
- Model: `{report['model']}`
- Remote run: `{report['run_id']}`
- Modal task: `{live['modal_task_id']}`
- GPU job elapsed time: `{live['elapsed_seconds']:.1f}` seconds
- GPUs: {gpu_lines}

## Long-horizon path

The controlled environment spans {long_horizon['horizon_steps']} steps and
compacts at steps {long_horizon['compaction_steps']}. Seeds
{long_horizon['seeds']} all passed the preregistered gate. The final two-step
recent tail cannot contain the hidden fact from step 1; the trained summary
channel must transmit it through every reset.

## Live E2E gate

The live Qwen/slime run had to show an execution-summary-execution path, exact
token provenance masks, shared logical-rollout rewards, independently
recomputed cross-trajectory GAE within `5e-5`, nonzero finite actor and critic
gradients, and a post-update checkpoint. A process exit code alone was not
accepted as evidence.

## Claim boundary

{report['claim_boundary']}

## Artifact hashes

```json
{json.dumps(report['artifact_hashes'], indent=2, sort_keys=True)}
```
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    output_dir = (args.output_dir or root / "results").resolve()
    report = collect_evidence(root)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "final_e2e_report.json"
    markdown_path = output_dir / "final_e2e_report.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({"passed": True, "json": str(json_path), "markdown": str(markdown_path)}, indent=2))


if __name__ == "__main__":
    main()
