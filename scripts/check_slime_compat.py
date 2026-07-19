#!/usr/bin/env python3
"""Check the out-of-tree integration against a pinned slime source tree."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]


SOURCE_CONTRACTS = {
    "slime/utils/types.py": (
        "rollout_id: int | None = None",
        "loss_mask: list[int] | None = None",
        "train_metadata: dict | None = None",
        "def append_response_tokens(",
    ),
    "slime/rollout/sglang_rollout.py": (
        "async def generate(args: Namespace, sample: Sample",
        "if isinstance(sample, list):",
        "samples_need_reward = [sample for sample in samples if sample.reward is None]",
        'current_sampling_params["sampling_seed"] = seed',
        'getattr(args, "sglang_enable_deterministic_inference", False)',
    ),
    "slime/ray/rollout.py": (
        '"rollout_ids": rollout_ids',
        '"sample_indices": [sample.index for sample in samples]',
        'train_data["rollout_mask_sums"]',
        "_validate_rollout_id_annotated(data)",
    ),
    "slime/backends/megatron_utils/loss.py": (
        "if args.custom_advantage_function_path is not None:",
        'custom_adv_fn(args, rollout_data)',
        'rollout_data["advantages"]',
        'rollout_data["returns"]',
    ),
    "slime/utils/arguments.py": (
        '"--custom-generate-function-path"',
        '"--custom-advantage-function-path"',
        '"--save-debug-train-data"',
        "if args.custom_config_path:",
        'args.use_critic = args.advantage_estimator == "ppo"',
        '"--custom-megatron-before-train-step-hook-path"',
    ),
    "slime/utils/train_dump_utils.py": (
        'rollout_data=rollout_data',
        'args.save_debug_train_data',
    ),
    "slime/utils/misc.py": (
        'module_path, _, attr = path.rpartition(".")',
    ),
    "slime/backends/megatron_utils/model.py": (
        'args.ci_save_grad_norm.format(',
        'torch.save(grad_norm, ci_save_grad_norm_path)',
        "custom_before_train_step_hook(args, rollout_id, step_id, model, optimizer, opt_param_scheduler)",
    ),
    "slime/backends/megatron_utils/initialize.py": (
        "if args.deterministic_mode:",
        "torch.backends.cudnn.deterministic = True",
        "torch.use_deterministic_algorithms(True, warn_only=False)",
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slime-root", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "slime_compatibility.json",
    )
    args = parser.parse_args()
    slime_root = args.slime_root.resolve()
    expected_commit = (ROOT / "integrations" / "slime" / "UPSTREAM_PIN").read_text().strip()
    actual_commit = subprocess.check_output(
        ["git", "-C", str(slime_root), "rev-parse", "HEAD"], text=True
    ).strip()

    critic_patch = ROOT / "integrations" / "slime" / "patches" / "compactionrl_critic.patch"
    forward_patch = subprocess.run(
        ["git", "-C", str(slime_root), "apply", "--check", str(critic_patch)],
        text=True,
        capture_output=True,
    )
    reverse_patch = subprocess.run(
        ["git", "-C", str(slime_root), "apply", "--reverse", "--check", str(critic_patch)],
        text=True,
        capture_output=True,
    )
    critic_patch_compatible = forward_patch.returncode == 0 or reverse_patch.returncode == 0

    checks = []
    for relative_path, needles in SOURCE_CONTRACTS.items():
        path = slime_root / relative_path
        source = path.read_text(encoding="utf-8")
        for needle in needles:
            checks.append(
                {
                    "file": relative_path,
                    "contract": needle,
                    "passed": needle in source,
                }
            )

    final_report_path = ROOT / "results" / "final_e2e_report.json"
    runtime_validation = {
        "status": "pending_gpu_cluster",
        "reason": "No passing committed live E2E report was found for this checkout",
    }
    if final_report_path.is_file():
        final_report = json.loads(final_report_path.read_text(encoding="utf-8"))
        if final_report.get("passed") and final_report.get("slime_commit") == expected_commit:
            runtime_validation = {
                "status": "passed_live_evidence_for_source_commit",
                "run_id": final_report.get("run_id"),
                "source_commit": final_report.get("source_commit"),
                "report": str(final_report_path.relative_to(ROOT)),
            }

    payload = {
        "framework": "THUDM/slime",
        "expected_commit": expected_commit,
        "actual_commit": actual_commit,
        "commit_matches": actual_commit == expected_commit,
        "source_contract_checks": checks,
        "all_source_contracts_pass": all(check["passed"] for check in checks),
        "compactionrl_critic_patch": {
            "path": str(critic_patch.relative_to(ROOT)),
            "compatible": critic_patch_compatible,
            "state": "already_applied" if reverse_patch.returncode == 0 else "cleanly_applicable",
            "forward_error": forward_patch.stderr.strip(),
            "reverse_error": reverse_patch.stderr.strip(),
        },
        "runtime_validation": runtime_validation,
        "known_constraint": "Actor and critic data-parallel size must be 1 so every compact sibling is visible to the rank-local custom advantage hook",
    }
    uv = shutil.which("uv")
    runtime_probe = {"passed": False, "status": "uv_not_found"}
    if uv:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = os.pathsep.join(
            [str(slime_root), str(ROOT), str(ROOT / "src")]
        )
        command = [
            uv,
            "run",
            "--python",
            "3.11",
            "--no-project",
            "python",
            str(ROOT / "scripts" / "probe_slime_sample_contract.py"),
            "--slime-root",
            str(slime_root),
            "--repro-root",
            str(ROOT),
        ]
        completed = subprocess.run(command, text=True, capture_output=True, env=environment)
        runtime_probe = {
            "passed": completed.returncode == 0,
            "status": "passed" if completed.returncode == 0 else "failed",
            "command": command,
            "stdout": completed.stdout.strip(),
            "stderr": completed.stderr.strip(),
        }
    payload["sample_runtime_probe"] = runtime_probe
    payload["passed"] = (
        payload["commit_matches"]
        and payload["all_source_contracts_pass"]
        and critic_patch_compatible
        and runtime_probe["passed"]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise SystemExit("slime compatibility contract failed")


if __name__ == "__main__":
    main()
