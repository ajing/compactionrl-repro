"""Modal runner for a real slime/SGLang/Megatron CompactionRL preflight.

GPU functions require ``--confirm spend_modal_credits``. The CPU-only image
inspection does not require confirmation.
"""

from __future__ import annotations

import modal
from pathlib import Path


APP_NAME = "compactionrl-slime-e2e"
GPU_CONFIRMATION = "spend_modal_credits"
SLIME_COMMIT = "fb42ae456fac8166afb604f13b30d22bb3c75053"
MEGATRON_COMMIT = "1dcf0dafa884ad52ffb243625717a3471643e087"
SLIME_IMAGE = (
    "slimerl/slime@sha256:"
    "a7317182c71d35712ee4edc86a5d1c313dc969efdf0026d339673299c186ea75"
)
PHASE11_HISTORICAL_CONTROL_RUN_DIR = (
    "/results/runs/20260720T163925Z_57c732fb7c2a_full_planphase10perfect_s223"
)
NATIVE_PYTHON = "/usr/bin/python3"
NATIVE_RAY = "/usr/local/bin/ray"
_entry_path = Path(__file__).resolve()
# Modal relocates the entry module to /root/modal_e2e.py inside the container.
# The repository has already been mounted at the remote fallback path there.
REPRO_ROOT = (
    _entry_path.parents[2]
    if len(_entry_path.parents) > 2
    else Path("/workspace/compactionrl-repro")
)


def local_source_identity() -> dict[str, object]:
    """Hash mounted source files, including uncommitted and untracked code."""

    import hashlib
    import subprocess

    commit = subprocess.check_output(
        ["git", "-C", str(REPRO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    status = subprocess.check_output(
        ["git", "-C", str(REPRO_ROOT), "status", "--porcelain"], text=True
    ).splitlines()
    digest = hashlib.sha256()
    roots = ("src", "integrations", "scripts", "configs", "tests")
    excluded_parts = {"__pycache__", ".pytest_cache"}
    files = sorted(
        path
        for root in roots
        for path in (REPRO_ROOT / root).rglob("*")
        if path.is_file()
        and not any(part in excluded_parts for part in path.parts)
        and not any(
            part.endswith((".egg-info", ".dist-info")) for part in path.parts
        )
    )
    for path in files:
        relative = path.relative_to(REPRO_ROOT).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        digest.update(path.read_bytes())
    return {
        "commit": commit,
        "dirty": bool(status),
        "status": status,
        "source_tree_sha256": digest.hexdigest(),
        "source_file_count": len(files),
    }


def validate_phase11_training_budget(
    *,
    seed: int,
    rollout_seed: int,
    num_rollout: int,
    critic_only_steps: int,
    rollout_batch_size: int,
    max_run_seconds: int,
    actor_lr: float,
    critic_lr: float,
    kl_loss_coef: float,
    kl_loss_type: str,
    max_tokens_per_gpu: int,
    resume_run_dir: str = "",
) -> None:
    """Refuse Phase-11 GPU allocation outside its recorded cost envelope."""

    import json
    import sys

    source_root = str(REPRO_ROOT / "src")
    if source_root not in sys.path:
        sys.path.insert(0, source_root)
    from compactionrl.phase11_budget import (
        validate_phase11_training_budget as validate_budget,
    )

    protocol_path = REPRO_ROOT / "configs" / "phase11_summary_only_kl.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    validate_budget(
        protocol,
        seed=seed,
        rollout_seed=rollout_seed,
        num_rollout=num_rollout,
        critic_only_steps=critic_only_steps,
        rollout_batch_size=rollout_batch_size,
        max_run_seconds=max_run_seconds,
        actor_lr=actor_lr,
        critic_lr=critic_lr,
        kl_loss_coef=kl_loss_coef,
        kl_loss_type=kl_loss_type,
        max_tokens_per_gpu=max_tokens_per_gpu,
        resume_run_dir=resume_run_dir,
    )


def validate_phase11_evaluation_budget(
    *,
    checkpoint_run_dir: str,
    checkpoint_iteration: int,
    arm: str,
    split: str,
    num_tasks: int,
    deterministic_rollout: bool,
    rollout_seed: int,
    full_context: bool,
    plan_schema_hint: bool,
    plan_example_hint: bool,
    task_type: str,
    dataset_name: str,
    max_eval_seconds: int,
) -> None:
    """Refuse Phase-11 evaluation before the 2xA10 function is allocated."""

    import json
    import sys

    source_root = str(REPRO_ROOT / "src")
    if source_root not in sys.path:
        sys.path.insert(0, source_root)
    from compactionrl.phase11_budget import (
        validate_phase11_evaluation_budget as validate_budget,
    )

    protocol_path = REPRO_ROOT / "configs" / "phase11_summary_only_kl.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    validate_budget(
        protocol,
        checkpoint_run_dir=checkpoint_run_dir,
        checkpoint_iteration=checkpoint_iteration,
        arm=arm,
        split=split,
        num_tasks=num_tasks,
        deterministic_rollout=deterministic_rollout,
        rollout_seed=rollout_seed,
        full_context=full_context,
        plan_schema_hint=plan_schema_hint,
        plan_example_hint=plan_example_hint,
        task_type=task_type,
        dataset_name=dataset_name,
        max_eval_seconds=max_eval_seconds,
    )


def is_phase11_candidate_evaluation(
    *, training_profile: str, checkpoint_run_dir: str
) -> bool:
    """Identify the Phase-11 profile or its exact persisted candidate."""

    import json

    if training_profile == "ordered_plan_phase11_summary_kl":
        return True
    protocol_path = REPRO_ROOT / "configs" / "phase11_summary_only_kl.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    candidate = protocol.get("stage2b_result", {}).get("candidate_run_dir")
    return bool(candidate and checkpoint_run_dir == candidate)


def validate_phase12_training_budget(**settings: object) -> None:
    """Refuse Phase-12 GPU allocation outside its frozen continuation pilot."""

    import json
    import sys

    source_root = str(REPRO_ROOT / "src")
    if source_root not in sys.path:
        sys.path.insert(0, source_root)
    from compactionrl.phase12_budget import validate_phase12_training_budget as validate

    protocol = json.loads(
        (REPRO_ROOT / "configs" / "phase12_kl_strength_pilot.json").read_text()
    )
    validate(protocol, **settings)


def validate_phase12_evaluation_budget(**settings: object) -> None:
    """Refuse Phase-12 evaluation until its exact checkpoint is authorized."""

    import json
    import sys

    source_root = str(REPRO_ROOT / "src")
    if source_root not in sys.path:
        sys.path.insert(0, source_root)
    from compactionrl.phase12_budget import validate_phase12_evaluation_budget as validate

    protocol = json.loads(
        (REPRO_ROOT / "configs" / "phase12_kl_strength_pilot.json").read_text()
    )
    validate(protocol, **settings)


def validate_phase13_training_budget(**settings: object) -> None:
    """Refuse Phase-13 GPU allocation outside its one-update mechanism probe."""

    import json
    import sys

    source_root = str(REPRO_ROOT / "src")
    if source_root not in sys.path:
        sys.path.insert(0, source_root)
    from compactionrl.phase13_budget import validate_phase13_training_budget as validate

    protocol = json.loads(
        (REPRO_ROOT / "configs" / "phase13_summary_auxiliary.json").read_text()
    )
    validate(protocol, **settings)


def validate_phase13_evaluation_budget(**settings: object) -> None:
    """Refuse Phase-13 evaluation outside its frozen one-shot dev screen."""

    import json
    import sys

    source_root = str(REPRO_ROOT / "src")
    if source_root not in sys.path:
        sys.path.insert(0, source_root)
    from compactionrl.phase13_budget import validate_phase13_evaluation_budget as validate

    protocol = json.loads(
        (REPRO_ROOT / "configs" / "phase13_summary_auxiliary.json").read_text()
    )
    validate(protocol, **settings)


def validate_phase14_training_budget(**settings: object) -> None:
    """Refuse Phase-14 GPU allocation outside its one-update mechanism probe."""

    import json
    import sys

    source_root = str(REPRO_ROOT / "src")
    if source_root not in sys.path:
        sys.path.insert(0, source_root)
    from compactionrl.phase14_budget import validate_phase14_training_budget as validate

    protocol = json.loads(
        (REPRO_ROOT / "configs" / "phase14_token_credit.json").read_text()
    )
    validate(protocol, **settings)


def validate_phase15_training_budget(**settings: object) -> None:
    """Refuse Phase-15 GPU allocation outside its one-update closure."""

    import json
    import sys

    source_root = str(REPRO_ROOT / "src")
    if source_root not in sys.path:
        sys.path.insert(0, source_root)
    from compactionrl.phase15_budget import validate_phase15_training_budget as validate

    protocol = json.loads(
        (REPRO_ROOT / "configs" / "phase15_token_credit_closure.json").read_text()
    )
    validate(protocol, **settings)


def validate_phase15_evaluation_budget(**settings: object) -> None:
    """Refuse Phase-15 actor diagnostics outside the frozen one-shot screen."""

    import json
    import sys

    source_root = str(REPRO_ROOT / "src")
    if source_root not in sys.path:
        sys.path.insert(0, source_root)
    from compactionrl.phase15_budget import validate_phase15_evaluation_budget as validate

    protocol = json.loads(
        (REPRO_ROOT / "configs" / "phase15_token_credit_closure.json").read_text()
    )
    validate(protocol, **settings)


def validate_phase16_training_budget(**settings: object) -> None:
    """Refuse Phase-16 GPU allocation outside its one-update mechanism probe."""

    import json
    import sys

    source_root = str(REPRO_ROOT / "src")
    if source_root not in sys.path:
        sys.path.insert(0, source_root)
    from compactionrl.phase16_budget import validate_phase16_training_budget as validate

    protocol = json.loads(
        (REPRO_ROOT / "configs" / "phase16_coverage_stop_credit.json").read_text()
    )
    validate(protocol, **settings)


def validate_phase16_evaluation_budget(**settings: object) -> None:
    """Refuse Phase-16 actor diagnostics outside the frozen one-shot screen."""

    import json
    import sys

    source_root = str(REPRO_ROOT / "src")
    if source_root not in sys.path:
        sys.path.insert(0, source_root)
    from compactionrl.phase16_budget import validate_phase16_evaluation_budget as validate

    protocol = json.loads(
        (REPRO_ROOT / "configs" / "phase16_coverage_stop_credit.json").read_text()
    )
    validate(protocol, **settings)


def validate_phase17_training_budget(**settings: object) -> None:
    """Refuse Phase-17 GPU allocation while its profile remains offline-only."""

    import json
    import sys

    source_root = str(REPRO_ROOT / "src")
    if source_root not in sys.path:
        sys.path.insert(0, source_root)
    from compactionrl.phase17_budget import validate_phase17_training_budget as validate

    protocol = json.loads(
        (REPRO_ROOT / "configs" / "phase17_causal_prefix_credit.json").read_text()
    )
    validate(protocol, **settings)


def validate_phase17_evaluation_budget(**settings: object) -> None:
    """Refuse Phase-17 evaluation until a diagnostic is separately registered."""

    import json
    import sys

    source_root = str(REPRO_ROOT / "src")
    if source_root not in sys.path:
        sys.path.insert(0, source_root)
    from compactionrl.phase17_budget import validate_phase17_evaluation_budget as validate

    protocol = json.loads(
        (REPRO_ROOT / "configs" / "phase17_causal_prefix_credit.json").read_text()
    )
    validate(protocol, **settings)


app = modal.App(APP_NAME)
models = modal.Volume.from_name("compactionrl-models", create_if_missing=True)
results = modal.Volume.from_name("compactionrl-results", create_if_missing=True)

image = (
    # Modal's legacy builder otherwise selects the image's Python 3.12 and
    # injects aiohttp 3.8.3, which cannot compile against CPython 3.12.
    modal.Image.from_registry(SLIME_IMAGE, add_python="3.11")
    .run_commands(
        f'test "$(git -C /root/Megatron-LM rev-parse HEAD)" = "{MEGATRON_COMMIT}"',
        f"git -C /root/slime fetch --depth 1 origin {SLIME_COMMIT}",
        f"git -C /root/slime checkout --detach {SLIME_COMMIT}",
        f"{NATIVE_PYTHON} -m pip install -e /root/slime --no-deps",
    )
    .add_local_dir(str(REPRO_ROOT), "/workspace/compactionrl-repro")
)


@app.function(image=image, timeout=15 * 60, volumes={"/results": results})
def inspect_image() -> dict:
    import json
    import os
    import subprocess
    import sys

    commands = {
        "modal_python": [sys.executable, "--version"],
        "native_python": [NATIVE_PYTHON, "--version"],
        "python_paths": [
            "bash",
            "-lc",
            "ls -l /usr/bin/python* /usr/local/bin/python* /opt/conda/bin/python* 2>/dev/null || true",
        ],
        "slime_commit": ["git", "-C", "/root/slime", "rev-parse", "HEAD"],
        "megatron_path": ["bash", "-lc", "test -d /root/Megatron-LM && echo /root/Megatron-LM"],
        "megatron_commit": ["git", "-C", "/root/Megatron-LM", "rev-parse", "HEAD"],
        "sglang": [NATIVE_PYTHON, "-c", "import sglang; print(sglang.__version__)"],
        "ray": [NATIVE_PYTHON, "-c", "import ray; print(ray.__version__)"],
        "ray_cli": [NATIVE_RAY, "--help"],
        "ray_cli_path": ["bash", "-lc", f"test -x {NATIVE_RAY} && head -n 1 {NATIVE_RAY}"],
        "torch": [NATIVE_PYTHON, "-c", "import torch; print(torch.__version__)"],
        "hf_cli": ["bash", "-lc", "command -v hf && head -n 1 \"$(command -v hf)\""],
        "integration_import": [
            sys.executable,
            "-c",
            "import sys; sys.path[:0]=['/workspace/compactionrl-repro','/workspace/compactionrl-repro/src']; from integrations.slime.rollout import generate; from compactionrl.adapters.slime import compactionrl_advantages; from scripts.audit_slime_e2e import audit_payloads; print('ok')",
        ],
        "critic_patch_compatible": [
            "bash",
            "-lc",
            "patch=/workspace/compactionrl-repro/integrations/slime/patches/compactionrl_critic.patch; git -C /root/slime apply --check \"$patch\" || git -C /root/slime apply --reverse --check \"$patch\"",
        ],
        "value_adapter_smoke": [
            "bash",
            "-lc",
            "PYTHONPATH=/root/Megatron-LM:/root/slime:/workspace/compactionrl-repro/src:/workspace/compactionrl-repro /usr/bin/python3 /workspace/compactionrl-repro/scripts/smoke_slime_value_adapter.py",
        ],
        "slime_train_cli": [
            "bash",
            "-lc",
            "cd /root/slime && PYTHONPATH=/root/Megatron-LM /usr/bin/python3 train.py --help >/tmp/slime-train-help 2>&1; rc=$?; if [[ $rc -ne 0 ]]; then tail -n 40 /tmp/slime-train-help; exit $rc; fi; for flag in --custom-generate-function-path --custom-advantage-function-path --save-debug-train-data --ci-save-grad-norm; do grep -q -- \"$flag\" /tmp/slime-train-help || { echo \"missing $flag\"; exit 1; }; done; echo ok",
        ],
    }
    output = {}
    for name, command in commands.items():
        completed = subprocess.run(command, text=True, capture_output=True)
        output[name] = {
            "returncode": completed.returncode,
            "stdout": completed.stdout.strip(),
            "stderr": completed.stderr.strip(),
        }
    output["passed"] = all(item["returncode"] == 0 for item in output.values())
    output["modal_task_id"] = os.environ.get("MODAL_TASK_ID")
    with open("/results/image_inspection.json", "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, sort_keys=True)
        handle.write("\n")
    results.commit()
    print(json.dumps(output, indent=2, sort_keys=True))
    return output


@app.function(image=image, timeout=10 * 60, volumes={"/models": models})
def inspect_token_credit_tokenizer() -> dict:
    """Exercise Phase-14 span alignment with the real frozen tokenizer."""

    import json
    import os
    import subprocess

    completed = subprocess.run(
        [
            NATIVE_PYTHON,
            "/workspace/compactionrl-repro/scripts/"
            "preflight_token_credit_tokenizer.py",
            "--model-path",
            "/models/Qwen2.5-0.5B-Instruct",
        ],
        text=True,
        capture_output=True,
        env={
            **os.environ,
            "PYTHONPATH": (
                "/workspace/compactionrl-repro/src:"
                "/workspace/compactionrl-repro"
            ),
        },
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr or completed.stdout)
    return json.loads(completed.stdout)


@app.function(image=image, gpu="A10", timeout=30 * 60, volumes={"/models": models, "/results": results})
def prepare_model() -> dict:
    import json
    import subprocess
    from datetime import datetime, timezone

    hf_path = "/models/Qwen2.5-0.5B-Instruct"
    torch_dist_path = "/models/Qwen2.5-0.5B-Instruct_torch_dist"
    log_path = "/results/model_prepare.log"
    script = f"""
set -euo pipefail
if [[ ! -f {hf_path}/config.json ]]; then
  hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir {hf_path}
fi
if [[ ! -f {torch_dist_path}/latest_checkpointed_iteration.txt ]]; then
  cd /root/slime
  source scripts/models/qwen2.5-0.5B.sh
PYTHONPATH=/root/Megatron-LM {NATIVE_PYTHON} tools/convert_hf_to_torch_dist.py \
    "${{MODEL_ARGS[@]}}" \
    --hf-checkpoint {hf_path} \
    --save {torch_dist_path}
fi
find {hf_path} -maxdepth 1 -type f -printf '%f %s\n' | sort
find {torch_dist_path} -maxdepth 3 -type f -printf '%P %s\n' | sort | head -n 100
"""
    with open(log_path, "w", encoding="utf-8") as log:
        completed = subprocess.run(
            ["bash", "-lc", script],
            text=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    models.commit()
    results.commit()
    payload = {
        "passed": completed.returncode == 0,
        "returncode": completed.returncode,
        "hf_path": hf_path,
        "torch_dist_path": torch_dist_path,
        "log_path": log_path,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    if completed.returncode != 0:
        raise RuntimeError(f"model preparation failed; inspect {log_path}")
    return payload


@app.function(image=image, gpu="A100", timeout=60 * 60, volumes={"/models": models, "/results": results})
def run_plan_grammar_sft(
    source_commit: str = "unknown",
    source_tree_sha256: str = "unknown",
    source_dirty: bool = True,
    seed: int = 23,
    num_epoch: int = 3,
    batch_size: int = 8,
    learning_rate: float = 2.0e-6,
    deterministic_training: bool = True,
) -> dict:
    """Clone action/terminal protocol tokens; summaries remain unsupervised."""
    import json
    import math
    import os
    import subprocess
    import time
    from datetime import datetime, timezone

    if seed < 0:
        raise ValueError("seed must be non-negative")
    if not 1 <= num_epoch <= 20:
        raise ValueError("num_epoch must be in [1, 20]")
    if batch_size <= 0 or 80 % batch_size != 0:
        raise ValueError("batch_size must be a positive divisor of 80")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")

    started_at = datetime.now(timezone.utc)
    safe_commit = "".join(character for character in source_commit if character.isalnum())[:12] or "unknown"
    run_id = f"{started_at.strftime('%Y%m%dT%H%M%SZ')}_{safe_commit}_plan_grammar_sft_s{seed}"
    run_dir = f"/results/runs/{run_id}"
    checkpoint_dir = f"{run_dir}/checkpoints"
    log_path = f"{run_dir}/train.log"
    os.makedirs(run_dir, exist_ok=True)
    environment = os.environ.copy()
    environment.update(
        {
            "SLIME_ROOT": "/root/slime",
            "MEGATRON_ROOT": "/root/Megatron-LM",
            "HF_CHECKPOINT": "/models/Qwen2.5-0.5B-Instruct",
            "TORCH_DIST_CHECKPOINT": "/models/Qwen2.5-0.5B-Instruct_torch_dist",
            "SAVE_DIR": checkpoint_dir,
            "PROMPT_DATA_PATH": "/workspace/compactionrl-repro/data/synthetic/plan_grammar_sft.jsonl",
            "NUM_EPOCH": str(num_epoch),
            "BATCH_SIZE": str(batch_size),
            "MAX_TOKENS_PER_GPU": "8192",
            "SFT_LR": str(learning_rate),
            "SAVE_INTERVAL": str(80 // batch_size),
            "SEED": str(seed),
            "DETERMINISTIC_TRAINING": "1" if deterministic_training else "0",
            "PYTHON_BIN": NATIVE_PYTHON,
            "RAY_BIN": NATIVE_RAY,
            "NCCL_NVLS_ENABLE": "0",
        }
    )
    gpu_inventory = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,uuid,memory.total,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
        capture_output=True,
    )
    manifest = {
        "schema_version": 1,
        "run_id": run_id,
        "run_dir": run_dir,
        "source_commit": source_commit,
        "source_tree_sha256": source_tree_sha256,
        "source_dirty": source_dirty,
        "slime_commit": SLIME_COMMIT,
        "megatron_commit": MEGATRON_COMMIT,
        "base_image": SLIME_IMAGE,
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "training_type": "action_terminal_plan_grammar_sft",
        "supervision": "action_protocol_and_terminal_plan_json",
        "summary_supervision": False,
        "train_split_only": True,
        "training_rows": 80,
        "num_epoch": num_epoch,
        "expected_updates": num_epoch * (80 // batch_size),
        "batch_size": batch_size,
        "max_tokens_per_gpu": 8192,
        "learning_rate": learning_rate,
        "seed": seed,
        "deterministic_training": deterministic_training,
        "checkpoint_dir": checkpoint_dir,
        "modal_task_id": os.environ.get("MODAL_TASK_ID"),
        "started_at": started_at.isoformat(),
        "gpu_inventory": gpu_inventory.stdout.strip().splitlines(),
    }
    with open(f"{run_dir}/run_manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    results.commit()

    started_clock = time.monotonic()
    try:
        with open(log_path, "w", encoding="utf-8") as log:
            completed = subprocess.run(
                ["bash", "/workspace/compactionrl-repro/integrations/slime/run_qwen25_05b_sft.sh"],
                text=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
            )
    finally:
        subprocess.run([NATIVE_RAY, "stop", "--force"], check=False)
        results.commit()

    payload = {
        **manifest,
        "passed": completed.returncode == 0,
        "returncode": completed.returncode,
        "log_path": log_path,
        "elapsed_seconds": time.monotonic() - started_clock,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(f"{run_dir}/status.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    results.commit()
    print(json.dumps(payload, indent=2, sort_keys=True))
    if completed.returncode != 0:
        raise RuntimeError(f"grammar SFT failed; inspect {log_path}")
    return payload


@app.function(image=image, gpu="A10", timeout=20 * 60, volumes={"/models": models, "/results": results})
def probe_policy(num_tasks: int = 4) -> dict:
    """Cheaply test command compliance and base reward before a 4-GPU run."""
    import json
    import subprocess

    output_path = "/results/protocol_probe.json"
    environment = {
        **__import__("os").environ,
        "PYTHONPATH": "/workspace/compactionrl-repro/src:/workspace/compactionrl-repro",
    }
    completed = subprocess.run(
        [
            NATIVE_PYTHON,
            "/workspace/compactionrl-repro/scripts/probe_policy.py",
            "--model",
            "/models/Qwen2.5-0.5B-Instruct",
            "--data",
            "/workspace/compactionrl-repro/data/synthetic/curriculum_train.jsonl",
            "--output",
            output_path,
            "--num-tasks",
            str(num_tasks),
        ],
        text=True,
        env=environment,
    )
    results.commit()
    if completed.returncode != 0:
        raise RuntimeError(f"policy probe failed with return code {completed.returncode}")
    with open(output_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


@app.function(image=image, gpu="A10:2", timeout=2 * 60 * 60, volumes={"/models": models, "/results": results})
def evaluate_checkpoint(
    source_commit: str = "unknown",
    source_tree_sha256: str = "unknown",
    source_dirty: bool = True,
    checkpoint_run_dir: str = "",
    checkpoint_iteration: int = -1,
    arm: str = "base",
    split: str = "dev",
    num_tasks: int = 60,
    deterministic_rollout: bool = False,
    rollout_seed: int = 42,
    full_context: bool = False,
    plan_schema_hint: bool = False,
    plan_example_hint: bool = False,
    task_type: str = "",
    dataset_name: str = "synthetic",
    max_eval_seconds: int = 2 * 60 * 60,
) -> dict:
    """Run deterministic held-out evaluation from a Megatron actor checkpoint."""
    import hashlib
    import json
    import os
    import shutil
    import subprocess
    import tempfile
    import time
    from datetime import datetime, timezone
    from pathlib import Path

    if arm not in {"base", "full", "summary_loss_masked", "stitched_bootstrap"}:
        raise ValueError(f"unknown evaluation arm: {arm!r}")
    if split not in {"dev", "test"}:
        raise ValueError("split must be dev or test")
    if not 1 <= num_tasks <= 60:
        raise ValueError("num_tasks must be in [1, 60]")
    if rollout_seed < 0:
        raise ValueError("rollout_seed must be non-negative")
    if plan_schema_hint and plan_example_hint:
        raise ValueError("select at most one plan hint profile")
    if task_type not in {"", "early_fact", "latest_update", "ordered_plan"}:
        raise ValueError(f"unknown task_type filter: {task_type!r}")
    if not dataset_name or not all(
        character.isalnum() or character in {"-", "_"}
        for character in dataset_name
    ):
        raise ValueError("dataset_name must use letters, digits, '-' or '_'")
    if checkpoint_iteration < -1:
        raise ValueError("checkpoint_iteration must be -1 (latest) or non-negative")
    if not 60 <= max_eval_seconds <= 2 * 60 * 60:
        raise ValueError("max_eval_seconds must be in [60, 7200]")
    checkpoint_view = None
    if checkpoint_run_dir:
        checkpoint_run_dir = os.path.normpath(checkpoint_run_dir)
        if not checkpoint_run_dir.startswith("/results/runs/"):
            raise ValueError("checkpoint_run_dir must be under /results/runs")
        checkpoint_source = f"{checkpoint_run_dir}/checkpoints"
        load_checkpoint = checkpoint_source
        checkpoint_run_id = Path(checkpoint_run_dir).name
        if checkpoint_iteration >= 0:
            iteration_name = f"iter_{checkpoint_iteration:07d}"
            iteration_dir = f"{checkpoint_source}/{iteration_name}"
            if not os.path.isdir(iteration_dir):
                raise ValueError(f"checkpoint iteration does not exist: {iteration_dir}")
            checkpoint_view = tempfile.mkdtemp(prefix="compactionrl-checkpoint-view-")
            os.symlink(iteration_dir, f"{checkpoint_view}/{iteration_name}", target_is_directory=True)
            with open(
                f"{checkpoint_view}/latest_checkpointed_iteration.txt", "w", encoding="utf-8"
            ) as handle:
                handle.write(f"{checkpoint_iteration}\n")
            load_checkpoint = checkpoint_view
            checkpoint_run_id += f"_iter{checkpoint_iteration:07d}"
    else:
        if checkpoint_iteration >= 0:
            raise ValueError("checkpoint_iteration requires checkpoint_run_dir")
        checkpoint_source = "/models/Qwen2.5-0.5B-Instruct_torch_dist"
        load_checkpoint = "/models/Qwen2.5-0.5B-Instruct_torch_dist"
        checkpoint_run_id = "base_qwen25_05b_instruct"

    started_at = datetime.now(timezone.utc)
    safe_commit = "".join(character for character in source_commit if character.isalnum())[:12] or "unknown"
    evaluation_profile = "fullctx4096" if full_context else "compacted1024x4"
    if plan_schema_hint:
        evaluation_profile += "_planhint"
    elif plan_example_hint:
        evaluation_profile += "_planexample"
    if task_type:
        evaluation_profile += f"_{task_type}"
    if dataset_name != "synthetic":
        evaluation_profile += f"_{dataset_name}"
    if checkpoint_iteration >= 0:
        evaluation_profile += f"_iter{checkpoint_iteration:07d}"
    checkpoint_tag = hashlib.sha256(checkpoint_run_id.encode("utf-8")).hexdigest()[:10]
    eval_id = (
        f"{started_at.strftime('%Y%m%dT%H%M%SZ')}_{safe_commit}_{arm}_ckpt{checkpoint_tag}_"
        f"{evaluation_profile}_{split}_n{num_tasks}"
    )
    eval_dir = f"/results/evaluations/{eval_id}"
    os.makedirs(eval_dir, exist_ok=True)

    source_data = Path(
        f"/workspace/compactionrl-repro/data/{dataset_name}/{split}.jsonl"
    )
    rows = [json.loads(line) for line in source_data.read_text(encoding="utf-8").splitlines()]
    if task_type:
        rows = [row for row in rows if row["metadata"]["task_type"] == task_type]
    rows = rows[:num_tasks]
    if len(rows) != num_tasks:
        raise ValueError(f"requested {num_tasks} tasks, but {source_data} only has {len(rows)}")
    eval_data_path = Path(eval_dir) / "heldout.jsonl"
    eval_data = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    eval_data_path.write_text(eval_data, encoding="utf-8")
    heldout_sha256 = hashlib.sha256(eval_data.encode("utf-8")).hexdigest()

    if full_context:
        config_path = (
            "/workspace/compactionrl-repro/integrations/slime/"
            + (
                "compactionrl_full_context_plan_example.yaml"
                if plan_example_hint
                else (
                    "compactionrl_full_context_plan_schema.yaml"
                    if plan_schema_hint
                    else "compactionrl_full_context.yaml"
                )
            )
        )
        eval_max_context_len = 4096
    elif plan_example_hint:
        config_path = (
            "/workspace/compactionrl-repro/integrations/slime/"
            "compactionrl_plan_example.yaml"
        )
        eval_max_context_len = 1024
    elif plan_schema_hint:
        config_path = (
            "/workspace/compactionrl-repro/integrations/slime/"
            "compactionrl_plan_schema.yaml"
        )
        eval_max_context_len = 1024
    else:
        config_path = {
            "base": "/workspace/compactionrl-repro/integrations/slime/compactionrl.yaml",
            "full": "/workspace/compactionrl-repro/integrations/slime/compactionrl.yaml",
            "summary_loss_masked": "/workspace/compactionrl-repro/integrations/slime/compactionrl_summary_loss_masked.yaml",
            "stitched_bootstrap": "/workspace/compactionrl-repro/integrations/slime/compactionrl_stitched_bootstrap.yaml",
        }[arm]
        eval_max_context_len = 1024
    environment = os.environ.copy()
    environment.update(
        {
            "SLIME_ROOT": "/root/slime",
            "MEGATRON_ROOT": "/root/Megatron-LM",
            "HF_CHECKPOINT": "/models/Qwen2.5-0.5B-Instruct",
            "LOAD_CHECKPOINT": load_checkpoint,
            "EVAL_DATA_PATH": str(eval_data_path),
            "EVAL_DIR": eval_dir,
            "PROMPT_DATA_PATH": "/workspace/compactionrl-repro/data/synthetic/curriculum_train.jsonl",
            "COMPACTIONRL_CONFIG_PATH": config_path,
            "TOTAL_GPUS": "2",
            "ROLLOUT_GPUS": "1",
            "SEED": "17",
            "ROLLOUT_SEED": str(rollout_seed),
            "DETERMINISTIC_ROLLOUT": "1" if deterministic_rollout else "0",
            "EVAL_MAX_CONTEXT_LEN": str(eval_max_context_len),
            "PYTHON_BIN": NATIVE_PYTHON,
            "RAY_BIN": NATIVE_RAY,
            "NCCL_NVLS_ENABLE": "0",
        }
    )
    manifest = {
        "schema_version": 1,
        "eval_id": eval_id,
        "eval_dir": eval_dir,
        "arm": arm,
        "split": split,
        "num_tasks": num_tasks,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 17,
        "rollout_seed": rollout_seed,
        "deterministic_rollout": deterministic_rollout,
        "full_context": full_context,
        "plan_schema_hint": plan_schema_hint,
        "plan_example_hint": plan_example_hint,
        "task_type_filter": task_type or None,
        "dataset_name": dataset_name,
        "source_data_path": str(source_data),
        "source_data_sha256": hashlib.sha256(source_data.read_bytes()).hexdigest(),
        "evaluation_profile": evaluation_profile,
        "eval_max_context_len": eval_max_context_len,
        "compaction_config_path": config_path,
        "checkpoint_run_id": checkpoint_run_id,
        "checkpoint_tag": checkpoint_tag,
        "checkpoint_iteration": checkpoint_iteration if checkpoint_iteration >= 0 else None,
        "checkpoint_source": checkpoint_source,
        "load_checkpoint": load_checkpoint,
        "source_commit": source_commit,
        "source_tree_sha256": source_tree_sha256,
        "source_dirty": source_dirty,
        "slime_commit": SLIME_COMMIT,
        "megatron_commit": MEGATRON_COMMIT,
        "base_image": SLIME_IMAGE,
        "heldout_sha256": heldout_sha256,
        "task_ids": [row["metadata"]["task_id"] for row in rows],
        "started_at": started_at.isoformat(),
        "modal_task_id": os.environ.get("MODAL_TASK_ID"),
        "max_eval_seconds": max_eval_seconds,
    }
    with open(f"{eval_dir}/eval_manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    results.commit()

    log_path = f"{eval_dir}/eval.log"
    started_clock = time.monotonic()
    completed = None
    timed_out = False
    try:
        with open(log_path, "w", encoding="utf-8") as log:
            try:
                completed = subprocess.run(
                    ["bash", "/workspace/compactionrl-repro/integrations/slime/run_qwen25_05b_eval.sh"],
                    text=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=environment,
                    timeout=max_eval_seconds,
                )
            except subprocess.TimeoutExpired:
                timed_out = True
                log.write(f"\nCost guard: evaluation exceeded {max_eval_seconds} seconds.\n")
                completed = subprocess.CompletedProcess([], 124)
    finally:
        subprocess.run([NATIVE_RAY, "stop", "--force"], check=False)
        if checkpoint_view is not None:
            shutil.rmtree(checkpoint_view, ignore_errors=True)
        results.commit()

    summary_path = f"{eval_dir}/evaluation.json"
    summary_log_path = f"{eval_dir}/summarize.log"
    if completed is not None and completed.returncode == 0:
        summary_command = [
            NATIVE_PYTHON,
            "/workspace/compactionrl-repro/scripts/summarize_eval_rollout.py",
            "--rollout-dump",
            f"{eval_dir}/rollout_eval_0.pt",
            "--output",
            summary_path,
            "--arm",
            arm,
            "--split",
            split,
            "--checkpoint-run-id",
            checkpoint_run_id,
        ]
        with open(summary_log_path, "w", encoding="utf-8") as log:
            summarized = subprocess.run(
                summary_command,
                text=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONPATH": "/workspace/compactionrl-repro/src:/workspace/compactionrl-repro"},
            )
    else:
        summarized = None

    payload = {
        "passed": completed is not None and completed.returncode == 0 and summarized is not None and summarized.returncode == 0,
        "returncode": completed.returncode if completed is not None else None,
        "summary_returncode": summarized.returncode if summarized is not None else None,
        "eval_id": eval_id,
        "eval_dir": eval_dir,
        "arm": arm,
        "split": split,
        "num_tasks": num_tasks,
        "rollout_seed": rollout_seed,
        "deterministic_rollout": deterministic_rollout,
        "full_context": full_context,
        "plan_schema_hint": plan_schema_hint,
        "plan_example_hint": plan_example_hint,
        "task_type_filter": task_type or None,
        "dataset_name": dataset_name,
        "evaluation_profile": evaluation_profile,
        "eval_max_context_len": eval_max_context_len,
        "checkpoint_run_id": checkpoint_run_id,
        "checkpoint_iteration": checkpoint_iteration if checkpoint_iteration >= 0 else None,
        "max_eval_seconds": max_eval_seconds,
        "timed_out": timed_out,
        "elapsed_seconds": time.monotonic() - started_clock,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(f"{eval_dir}/status.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    results.commit()
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise RuntimeError(f"held-out evaluation failed; inspect {log_path}")
    return payload


@app.function(image=image, gpu="A10:4", timeout=6 * 60 * 60, volumes={"/models": models, "/results": results})
def run_one_batch(
    source_commit: str = "unknown",
    source_tree_sha256: str = "unknown",
    source_dirty: bool = True,
    arm: str = "full",
    seed: int = 1234,
    num_rollout: int = 1,
    critic_only_steps: int = 0,
    resume_run_dir: str = "",
    warmstart_run_dir: str = "",
    warmstart_iteration: int = -1,
    training_profile: str = "phase1",
    max_tokens_per_gpu: int = 4096,
    actor_lr: float = 2.0e-6,
    critic_lr: float = 3.0e-6,
    kl_loss_coef: float = 0.0,
    kl_loss_type: str = "k3",
    deterministic_rollout: bool = False,
    deterministic_training: bool = False,
    rollout_seed: int = 42,
    rollout_batch_size: int = 8,
    max_run_seconds: int = 6 * 60 * 60,
) -> dict:
    import hashlib
    import json
    import math
    import os
    import subprocess
    import time
    from datetime import datetime, timezone

    if arm not in {"full", "summary_loss_masked", "stitched_bootstrap"}:
        raise ValueError(f"unknown experiment arm: {arm!r}")
    ordered_plan_profiles = {
        "ordered_plan_phase2",
        "ordered_plan_phase2_reward_gated",
        "ordered_plan_phase3_reward_gated",
        "ordered_plan_phase4_reward_gated",
        "ordered_plan_phase5_reward_gated",
        "ordered_plan_phase5_positive_advantages",
        "ordered_plan_phase6_reward_gated",
        "ordered_plan_phase6_positive_advantages",
        "ordered_plan_phase7_reward_gated",
        "ordered_plan_phase7_fidelity_reward",
        "ordered_plan_phase8_reward_gated",
        "ordered_plan_phase8_dense_failure_fidelity",
        "ordered_plan_phase9_dense_signed",
        "ordered_plan_phase9_dense_positive_advantages",
        "ordered_plan_phase10_any_success",
        "ordered_plan_phase10_perfect_fidelity",
        "ordered_plan_phase11_summary_kl",
        "ordered_plan_phase12_summary_kl003",
        "ordered_plan_phase13_summary_aux",
        "ordered_plan_phase14_token_credit",
        "ordered_plan_phase15_token_credit_closure",
        "ordered_plan_phase16_coverage_stop",
        "ordered_plan_phase17_causal_prefix",
    }
    reward_gated_profiles = {
        "ordered_plan_phase2_reward_gated",
        "ordered_plan_phase3_reward_gated",
        "ordered_plan_phase4_reward_gated",
        "ordered_plan_phase5_reward_gated",
        "ordered_plan_phase5_positive_advantages",
        "ordered_plan_phase6_reward_gated",
        "ordered_plan_phase6_positive_advantages",
        "ordered_plan_phase7_reward_gated",
        "ordered_plan_phase7_fidelity_reward",
        "ordered_plan_phase8_reward_gated",
        "ordered_plan_phase8_dense_failure_fidelity",
        "ordered_plan_phase9_dense_signed",
        "ordered_plan_phase9_dense_positive_advantages",
        "ordered_plan_phase10_any_success",
        "ordered_plan_phase10_perfect_fidelity",
        "ordered_plan_phase11_summary_kl",
        "ordered_plan_phase12_summary_kl003",
    }
    phase5_profiles = {
        "ordered_plan_phase5_reward_gated",
        "ordered_plan_phase5_positive_advantages",
    }
    phase6_profiles = {
        "ordered_plan_phase6_reward_gated",
        "ordered_plan_phase6_positive_advantages",
    }
    phase7_profiles = {
        "ordered_plan_phase7_reward_gated",
        "ordered_plan_phase7_fidelity_reward",
    }
    phase8_profiles = {
        "ordered_plan_phase8_reward_gated",
        "ordered_plan_phase8_dense_failure_fidelity",
    }
    phase9_profiles = {
        "ordered_plan_phase9_dense_signed",
        "ordered_plan_phase9_dense_positive_advantages",
    }
    phase10_profiles = {
        "ordered_plan_phase10_any_success",
        "ordered_plan_phase10_perfect_fidelity",
    }
    phase11_profiles = {"ordered_plan_phase11_summary_kl"}
    phase12_profiles = {"ordered_plan_phase12_summary_kl003"}
    phase13_profiles = {"ordered_plan_phase13_summary_aux"}
    phase14_profiles = {"ordered_plan_phase14_token_credit"}
    phase15_profiles = {"ordered_plan_phase15_token_credit_closure"}
    phase16_profiles = {"ordered_plan_phase16_coverage_stop"}
    phase17_profiles = {"ordered_plan_phase17_causal_prefix"}
    dense_failure_fidelity_profiles = {
        "ordered_plan_phase8_dense_failure_fidelity",
        *phase9_profiles,
        *phase10_profiles,
        *phase11_profiles,
        *phase12_profiles,
        *phase13_profiles,
        *phase14_profiles,
        *phase15_profiles,
        *phase16_profiles,
        *phase17_profiles,
    }
    dense_positive_advantage_profiles = {
        "ordered_plan_phase9_dense_positive_advantages",
        *phase10_profiles,
        *phase11_profiles,
        *phase12_profiles,
        *phase13_profiles,
        *phase14_profiles,
        *phase15_profiles,
        *phase16_profiles,
        *phase17_profiles,
    }
    perfect_fidelity_profiles = {
        "ordered_plan_phase10_perfect_fidelity",
        *phase11_profiles,
        *phase12_profiles,
        *phase13_profiles,
        *phase14_profiles,
        *phase15_profiles,
        *phase16_profiles,
        *phase17_profiles,
    }
    summary_only_kl_profiles = phase11_profiles | phase12_profiles
    summary_auxiliary_profiles = phase13_profiles
    summary_token_credit_profiles = (
        phase14_profiles | phase15_profiles | phase16_profiles | phase17_profiles
    )
    coverage_stop_profiles = phase16_profiles | phase17_profiles
    causal_prefix_profiles = phase17_profiles
    fidelity_reward_profiles = {
        "ordered_plan_phase7_fidelity_reward",
        *dense_failure_fidelity_profiles,
    }
    positive_advantage_profiles = {
        "ordered_plan_phase5_positive_advantages",
        "ordered_plan_phase6_positive_advantages",
        *dense_positive_advantage_profiles,
        *phase13_profiles,
        *phase14_profiles,
        *phase15_profiles,
        *phase16_profiles,
        *phase17_profiles,
    }
    if training_profile not in {"phase1", *ordered_plan_profiles}:
        raise ValueError(f"unknown training profile: {training_profile!r}")
    profile_summary_token_credit_coefficient = (
        0.125
        if training_profile in coverage_stop_profiles
        else 0.25
        if training_profile in summary_token_credit_profiles
        else 0.0
    )
    profile_negative_event_prefix_fraction = (
        0.75 if training_profile in causal_prefix_profiles else 0.0
    )
    profile_maximum_negative_event_prefix_tokens = (
        8 if training_profile in causal_prefix_profiles else 0
    )
    profile_negative_event_prefix_markers = (
        "MILESTONES:|MILESTONE|ORDERED PLAN:|PLAN:"
        if training_profile in causal_prefix_profiles
        else ""
    )
    if training_profile in ordered_plan_profiles and arm != "full":
        raise ValueError("ordered-plan phase2 profiles support only the full CompactRL arm")
    if num_rollout <= 0 or num_rollout > 100:
        raise ValueError("num_rollout must be in [1, 100]")
    if critic_only_steps < 0 or critic_only_steps >= num_rollout:
        raise ValueError("critic_only_steps must be non-negative and smaller than num_rollout")
    if max_tokens_per_gpu <= 0:
        raise ValueError("max_tokens_per_gpu must be positive")
    if actor_lr <= 0:
        raise ValueError("actor_lr must be positive")
    if critic_lr <= 0:
        raise ValueError("critic_lr must be positive")
    if not math.isfinite(kl_loss_coef) or kl_loss_coef < 0:
        raise ValueError("kl_loss_coef must be finite and non-negative")
    if kl_loss_type not in {"k1", "k2", "k3", "low_var_kl"}:
        raise ValueError("kl_loss_type must be k1, k2, k3, or low_var_kl")
    if training_profile in summary_only_kl_profiles and kl_loss_coef <= 0:
        raise ValueError("summary-only KL profiles require a positive kl_loss_coef")
    if rollout_seed < 0:
        raise ValueError("rollout_seed must be non-negative")
    if not 1 <= rollout_batch_size <= 64:
        raise ValueError("rollout_batch_size must be in [1, 64]")
    if not 60 <= max_run_seconds <= 6 * 60 * 60:
        raise ValueError("max_run_seconds must be in [60, 21600]")
    if resume_run_dir and warmstart_run_dir:
        raise ValueError("resume_run_dir and warmstart_run_dir are mutually exclusive")
    if warmstart_iteration < -1:
        raise ValueError("warmstart_iteration must be -1 (latest) or non-negative")
    if warmstart_iteration >= 0 and not warmstart_run_dir:
        raise ValueError("warmstart_iteration requires warmstart_run_dir")
    selected_warmstart_iteration = None
    if resume_run_dir:
        resume_run_dir = os.path.normpath(resume_run_dir)
        if not resume_run_dir.startswith("/results/runs/"):
            raise ValueError("resume_run_dir must be under /results/runs")
        actor_tracker = f"{resume_run_dir}/checkpoints/latest_checkpointed_iteration.txt"
        critic_tracker = f"{resume_run_dir}/checkpoints/critic/latest_checkpointed_iteration.txt"
        with open(actor_tracker, "r", encoding="utf-8") as handle:
            actor_iteration = int(handle.read().strip())
        with open(critic_tracker, "r", encoding="utf-8") as handle:
            critic_iteration = int(handle.read().strip())
        if actor_iteration != critic_iteration:
            raise ValueError(
                f"actor/critic resume iterations differ: {actor_iteration} != {critic_iteration}"
            )
        start_rollout_id = actor_iteration + 1
        if start_rollout_id >= num_rollout:
            raise ValueError(
                f"resume starts at rollout {start_rollout_id}, but num_rollout={num_rollout}"
            )
    elif warmstart_run_dir:
        warmstart_run_dir = os.path.normpath(warmstart_run_dir)
        if not warmstart_run_dir.startswith("/results/runs/"):
            raise ValueError("warmstart_run_dir must be under /results/runs")
        warmstart_checkpoint_dir = f"{warmstart_run_dir}/checkpoints"
        actor_tracker = f"{warmstart_checkpoint_dir}/latest_checkpointed_iteration.txt"
        with open(actor_tracker, "r", encoding="utf-8") as handle:
            latest_warmstart_iteration = int(handle.read().strip())
        selected_warmstart_iteration = (
            latest_warmstart_iteration if warmstart_iteration < 0 else warmstart_iteration
        )
        selected_warmstart_dir = (
            f"{warmstart_checkpoint_dir}/iter_{selected_warmstart_iteration:07d}"
        )
        if not os.path.isdir(selected_warmstart_dir):
            raise ValueError(f"warm-start checkpoint iteration is missing: {selected_warmstart_dir}")
        start_rollout_id = 0
    else:
        selected_warmstart_iteration = None
        start_rollout_id = 0
    effective_num_rollout = num_rollout - start_rollout_id
    started_at = datetime.now(timezone.utc)
    safe_commit = "".join(character for character in source_commit if character.isalnum())[:12] or "unknown"
    profile_tag = {
        "phase1": "phase1",
        "ordered_plan_phase2": "planphase2",
        "ordered_plan_phase2_reward_gated": "planphase2gated",
        "ordered_plan_phase3_reward_gated": "planphase3gated",
        "ordered_plan_phase4_reward_gated": "planphase4gated",
        "ordered_plan_phase5_reward_gated": "planphase5gated",
        "ordered_plan_phase5_positive_advantages": "planphase5positive",
        "ordered_plan_phase6_reward_gated": "planphase6gated",
        "ordered_plan_phase6_positive_advantages": "planphase6positive",
        "ordered_plan_phase7_reward_gated": "planphase7gated",
        "ordered_plan_phase7_fidelity_reward": "planphase7fidelity",
        "ordered_plan_phase8_reward_gated": "planphase8gated",
        "ordered_plan_phase8_dense_failure_fidelity": "planphase8dense",
        "ordered_plan_phase9_dense_signed": "planphase9signed",
        "ordered_plan_phase9_dense_positive_advantages": "planphase9positive",
        "ordered_plan_phase10_any_success": "planphase10any",
        "ordered_plan_phase10_perfect_fidelity": "planphase10perfect",
        "ordered_plan_phase11_summary_kl": "planphase11summarykl",
        "ordered_plan_phase12_summary_kl003": "planphase12summarykl003",
        "ordered_plan_phase13_summary_aux": "planphase13summaryaux",
        "ordered_plan_phase14_token_credit": "planphase14tokencredit",
        "ordered_plan_phase15_token_credit_closure": "planphase15tokencredit",
        "ordered_plan_phase16_coverage_stop": "planphase16coveragestop",
        "ordered_plan_phase17_causal_prefix": "planphase17causalprefix",
    }[training_profile]
    run_id = f"{started_at.strftime('%Y%m%dT%H%M%SZ')}_{safe_commit}_{arm}_{profile_tag}_s{seed}"
    run_dir = f"/results/runs/{run_id}"
    log_path = f"{run_dir}/train.log"
    os.makedirs(run_dir, exist_ok=True)
    if training_profile not in ordered_plan_profiles:
        compactionrl_config_path = {
            "full": "/workspace/compactionrl-repro/integrations/slime/compactionrl.yaml",
            "summary_loss_masked": "/workspace/compactionrl-repro/integrations/slime/compactionrl_summary_loss_masked.yaml",
            "stitched_bootstrap": "/workspace/compactionrl-repro/integrations/slime/compactionrl_stitched_bootstrap.yaml",
        }[arm]
    elif training_profile in summary_auxiliary_profiles:
        compactionrl_config_path = (
            "/workspace/compactionrl-repro/integrations/slime/"
            "compactionrl_plan_example_dense_failure_perfect_fidelity_summary_aux.yaml"
        )
    elif training_profile in causal_prefix_profiles:
        compactionrl_config_path = (
            "/workspace/compactionrl-repro/integrations/slime/"
            "compactionrl_plan_example_dense_failure_perfect_fidelity_causal_prefix.yaml"
        )
    elif training_profile in coverage_stop_profiles:
        compactionrl_config_path = (
            "/workspace/compactionrl-repro/integrations/slime/"
            "compactionrl_plan_example_dense_failure_perfect_fidelity_coverage_stop.yaml"
        )
    elif training_profile in summary_token_credit_profiles:
        compactionrl_config_path = (
            "/workspace/compactionrl-repro/integrations/slime/"
            "compactionrl_plan_example_dense_failure_perfect_fidelity_token_credit.yaml"
        )
    elif training_profile in summary_only_kl_profiles:
        compactionrl_config_path = (
            "/workspace/compactionrl-repro/integrations/slime/"
            "compactionrl_plan_example_dense_failure_perfect_fidelity_summary_kl.yaml"
        )
    elif training_profile in perfect_fidelity_profiles:
        compactionrl_config_path = (
            "/workspace/compactionrl-repro/integrations/slime/"
            "compactionrl_plan_example_dense_failure_perfect_fidelity.yaml"
        )
    elif training_profile in dense_positive_advantage_profiles:
        compactionrl_config_path = (
            "/workspace/compactionrl-repro/integrations/slime/"
            "compactionrl_plan_example_dense_failure_positive_advantages.yaml"
        )
    elif training_profile in dense_failure_fidelity_profiles:
        compactionrl_config_path = (
            "/workspace/compactionrl-repro/integrations/slime/"
            "compactionrl_plan_example_dense_failure_fidelity_reward.yaml"
        )
    elif training_profile in fidelity_reward_profiles:
        compactionrl_config_path = (
            "/workspace/compactionrl-repro/integrations/slime/"
            "compactionrl_plan_example_fidelity_reward.yaml"
        )
    elif training_profile in positive_advantage_profiles:
        compactionrl_config_path = (
            "/workspace/compactionrl-repro/integrations/slime/"
            "compactionrl_plan_example_positive_advantages.yaml"
        )
    elif training_profile in reward_gated_profiles:
        compactionrl_config_path = (
            "/workspace/compactionrl-repro/integrations/slime/"
            "compactionrl_plan_example_reward_gated.yaml"
        )
    else:
        compactionrl_config_path = "/workspace/compactionrl-repro/integrations/slime/compactionrl_plan_example.yaml"
    environment = os.environ.copy()
    environment.update(
        {
            "SLIME_ROOT": "/root/slime",
            "MEGATRON_ROOT": "/root/Megatron-LM",
            "HF_CHECKPOINT": "/models/Qwen2.5-0.5B-Instruct",
            "TORCH_DIST_CHECKPOINT": "/models/Qwen2.5-0.5B-Instruct_torch_dist",
            "SAVE_DIR": f"{run_dir}/checkpoints",
            "NUM_ROLLOUT": str(num_rollout),
            "NUM_CRITIC_ONLY_STEPS": str(critic_only_steps),
            "ROLLOUT_BATCH_SIZE": str(rollout_batch_size),
            "GLOBAL_BATCH_SIZE": str(rollout_batch_size),
            "MAX_TOKENS_PER_GPU": str(max_tokens_per_gpu),
            "ACTOR_LR": str(actor_lr),
            "CRITIC_LR": str(critic_lr),
            "KL_LOSS_COEF": str(kl_loss_coef),
            "KL_LOSS_TYPE": kl_loss_type,
            "ROLLOUT_SEED": str(rollout_seed),
            "DETERMINISTIC_ROLLOUT": "1" if deterministic_rollout else "0",
            "DETERMINISTIC_TRAINING": "1" if deterministic_training else "0",
            "SAVE_DEBUG_ROLLOUTS": "1",
            "SAVE_INTERVAL": str(
                2
                if training_profile == "ordered_plan_phase12_summary_kl003"
                else num_rollout
            ),
            "TOTAL_GPUS": "4",
            "ACTOR_GPUS": "1",
            "ROLLOUT_GPUS": "2",
            "TENSOR_PARALLEL_SIZE": "1",
            "PYTHON_BIN": NATIVE_PYTHON,
            "RAY_BIN": NATIVE_RAY,
            "NCCL_NVLS_ENABLE": "0",
            "PROMPT_DATA_PATH": (
                "/workspace/compactionrl-repro/data/synthetic_phase10/ordered_plan_train.jsonl"
                if training_profile in phase10_profiles
                or training_profile in phase11_profiles
                or training_profile in phase12_profiles
                or training_profile in phase13_profiles
                or training_profile in phase14_profiles
                or training_profile in phase15_profiles
                or training_profile in phase16_profiles
                or training_profile in phase17_profiles
                else (
                    "/workspace/compactionrl-repro/data/synthetic_phase9/ordered_plan_train.jsonl"
                    if training_profile in phase9_profiles
                    else (
                        "/workspace/compactionrl-repro/data/synthetic_phase8/ordered_plan_train.jsonl"
                        if training_profile in phase8_profiles
                        else (
                            "/workspace/compactionrl-repro/data/synthetic_phase7/ordered_plan_train.jsonl"
                            if training_profile in phase7_profiles
                            else (
                                "/workspace/compactionrl-repro/data/synthetic_phase6/ordered_plan_train.jsonl"
                                if training_profile in phase6_profiles
                                else (
                                    "/workspace/compactionrl-repro/data/synthetic_phase5/ordered_plan_train.jsonl"
                                    if training_profile in phase5_profiles
                                    else (
                                        "/workspace/compactionrl-repro/data/synthetic_phase4/ordered_plan_train.jsonl"
                                        if training_profile == "ordered_plan_phase4_reward_gated"
                                        else (
                                            "/workspace/compactionrl-repro/data/synthetic_phase3/ordered_plan_train.jsonl"
                                            if training_profile == "ordered_plan_phase3_reward_gated"
                                            else (
                                                "/workspace/compactionrl-repro/data/synthetic/ordered_plan_train.jsonl"
                                                if training_profile in ordered_plan_profiles
                                                else "/workspace/compactionrl-repro/data/synthetic/curriculum_train.jsonl"
                                            )
                                        )
                                    )
                                )
                            )
                        )
                    )
                )
            ),
            "COMPACTIONRL_CONFIG_PATH": compactionrl_config_path,
            "SEED": str(seed),
        }
    )
    if resume_run_dir:
        environment["LOAD_DIR"] = f"{resume_run_dir}/checkpoints"
        environment["CRITIC_LOAD_DIR"] = f"{resume_run_dir}/checkpoints/critic"
    elif warmstart_run_dir:
        environment["WARMSTART_DIR"] = f"{warmstart_run_dir}/checkpoints"
        environment["WARMSTART_ITERATION"] = str(selected_warmstart_iteration)
    prompt_data_path = environment["PROMPT_DATA_PATH"]
    prompt_data_sha256 = hashlib.sha256()
    with open(prompt_data_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            prompt_data_sha256.update(chunk)
    gpu_inventory = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,uuid,memory.total,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
        capture_output=True,
    )
    manifest = {
        "schema_version": 1,
        "run_id": run_id,
        "run_dir": run_dir,
        "source_commit": source_commit,
        "source_tree_sha256": source_tree_sha256,
        "source_dirty": source_dirty,
        "slime_commit": SLIME_COMMIT,
        "megatron_commit": MEGATRON_COMMIT,
        "base_image": SLIME_IMAGE,
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "arm": arm,
        "seed": seed,
        "expected_critic_updates_per_rollout": 2,
        "start_rollout_id": start_rollout_id,
        "effective_num_rollout": effective_num_rollout,
        "resume_run_dir": resume_run_dir or None,
        "warmstart_run_dir": warmstart_run_dir or None,
        "warmstart_iteration": selected_warmstart_iteration,
        "training_profile": training_profile,
        "prompt_data_sha256": prompt_data_sha256.hexdigest(),
        "actor_requires_positive_reward": (
            training_profile in reward_gated_profiles
        ),
        "actor_positive_reward_advantages_only": (
            training_profile in positive_advantage_profiles
        ),
        "actor_reward_threshold": (
            0.999 if training_profile in perfect_fidelity_profiles else 0.0
        ),
        "summary_only_kl_loss": training_profile in summary_only_kl_profiles,
        "summary_fidelity_auxiliary_coefficient": (
            0.25 if training_profile in summary_auxiliary_profiles else 0.0
        ),
        "summary_token_credit_coefficient": (
            profile_summary_token_credit_coefficient
        ),
        "post_coverage_tail_token_credit": (
            -0.02 if training_profile in coverage_stop_profiles else 0.0
        ),
        "maximum_post_coverage_tail_mass": (
            0.5 if training_profile in coverage_stop_profiles else 0.0
        ),
        "negative_event_prefix_fraction": (
            profile_negative_event_prefix_fraction
        ),
        "maximum_negative_event_prefix_tokens": (
            profile_maximum_negative_event_prefix_tokens
        ),
        "negative_event_prefix_markers": (
            profile_negative_event_prefix_markers
        ),
        "summary_reward_mode": (
            "ordered_plan_dense_failure_fidelity"
            if training_profile in dense_failure_fidelity_profiles
            else (
                "ordered_plan_fidelity"
                if training_profile in fidelity_reward_profiles
                else "none"
            )
        ),
        "summary_reward_aggregation": (
            "minimum" if training_profile in fidelity_reward_profiles else None
        ),
        "rollout_batch_size": rollout_batch_size,
        "max_tokens_per_gpu": max_tokens_per_gpu,
        "actor_lr": actor_lr,
        "critic_lr": critic_lr,
        "kl_loss_coef": kl_loss_coef,
        "kl_loss_type": kl_loss_type,
        "rollout_seed": rollout_seed,
        "deterministic_rollout": deterministic_rollout,
        "deterministic_training": deterministic_training,
        "modal_task_id": os.environ.get("MODAL_TASK_ID"),
        "started_at": started_at.isoformat(),
        "gpu_inventory": gpu_inventory.stdout.strip().splitlines(),
        "max_run_seconds": max_run_seconds,
        "environment": {
            key: environment[key]
            for key in (
                "NUM_ROLLOUT",
                "NUM_CRITIC_ONLY_STEPS",
                "ROLLOUT_BATCH_SIZE",
                "GLOBAL_BATCH_SIZE",
                "MAX_TOKENS_PER_GPU",
                "ACTOR_LR",
                "CRITIC_LR",
                "KL_LOSS_COEF",
                "KL_LOSS_TYPE",
                "ROLLOUT_SEED",
                "DETERMINISTIC_ROLLOUT",
                "DETERMINISTIC_TRAINING",
                "SAVE_DEBUG_ROLLOUTS",
                "SAVE_INTERVAL",
                "TOTAL_GPUS",
                "ACTOR_GPUS",
                "ROLLOUT_GPUS",
                "TENSOR_PARALLEL_SIZE",
                "PYTHON_BIN",
                "RAY_BIN",
                "NCCL_NVLS_ENABLE",
                "PROMPT_DATA_PATH",
                "COMPACTIONRL_CONFIG_PATH",
                "SEED",
                *(
                    ('LOAD_DIR', 'CRITIC_LOAD_DIR')
                    if resume_run_dir
                    else (
                        ('WARMSTART_DIR', 'WARMSTART_ITERATION')
                        if warmstart_run_dir
                        else ()
                    )
                ),
            )
        },
    }
    with open(f"{run_dir}/run_manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    with open("/results/latest_run.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "run_id": run_id,
                "run_dir": run_dir,
                "source_commit": source_commit,
                "arm": arm,
                "training_profile": training_profile,
                "actor_requires_positive_reward": (
                    training_profile in reward_gated_profiles
                ),
                "actor_positive_reward_advantages_only": (
                    training_profile in positive_advantage_profiles
                ),
                "actor_reward_threshold": (
                    0.999 if training_profile in perfect_fidelity_profiles else 0.0
                ),
                "summary_only_kl_loss": training_profile in summary_only_kl_profiles,
                "summary_fidelity_auxiliary_coefficient": (
                    0.25 if training_profile in summary_auxiliary_profiles else 0.0
                ),
                "summary_token_credit_coefficient": (
                    profile_summary_token_credit_coefficient
                ),
                "post_coverage_tail_token_credit": (
                    -0.02 if training_profile in coverage_stop_profiles else 0.0
                ),
                "maximum_post_coverage_tail_mass": (
                    0.5 if training_profile in coverage_stop_profiles else 0.0
                ),
                "negative_event_prefix_fraction": (
                    profile_negative_event_prefix_fraction
                ),
                "maximum_negative_event_prefix_tokens": (
                    profile_maximum_negative_event_prefix_tokens
                ),
                "negative_event_prefix_markers": (
                    profile_negative_event_prefix_markers
                ),
                "summary_reward_mode": (
                    "ordered_plan_dense_failure_fidelity"
                    if training_profile in dense_failure_fidelity_profiles
                    else (
                        "ordered_plan_fidelity"
                        if training_profile in fidelity_reward_profiles
                        else "none"
                    )
                ),
                "seed": seed,
                "num_rollout": num_rollout,
                "rollout_batch_size": rollout_batch_size,
                "actor_lr": actor_lr,
                "critic_lr": critic_lr,
                "kl_loss_coef": kl_loss_coef,
                "kl_loss_type": kl_loss_type,
                "rollout_seed": rollout_seed,
                "deterministic_rollout": deterministic_rollout,
                "deterministic_training": deterministic_training,
                "started_at": started_at.isoformat(),
            },
            handle,
            indent=2,
            sort_keys=True,
        )
        handle.write("\n")
    results.commit()
    command = ["bash", "/workspace/compactionrl-repro/integrations/slime/run_qwen25_05b_8gpu.sh"]
    started_clock = time.monotonic()
    timed_out = False
    try:
        with open(log_path, "w", encoding="utf-8") as log:
            try:
                completed = subprocess.run(
                    command,
                    text=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=environment,
                    timeout=max_run_seconds,
                )
            except subprocess.TimeoutExpired:
                timed_out = True
                log.write(f"\nCost guard: training exceeded {max_run_seconds} seconds.\n")
                completed = subprocess.CompletedProcess(command, 124)
    finally:
        subprocess.run([NATIVE_RAY, "stop", "--force"], check=False)
        results.commit()

    payload = {
        "passed": completed.returncode == 0,
        "returncode": completed.returncode,
        "run_id": run_id,
        "log_path": log_path,
        "run_dir": run_dir,
        "source_commit": source_commit,
        "source_tree_sha256": source_tree_sha256,
        "source_dirty": source_dirty,
        "arm": arm,
        "seed": seed,
        "num_rollout": num_rollout,
        "critic_only_steps": critic_only_steps,
        "start_rollout_id": start_rollout_id,
        "effective_num_rollout": effective_num_rollout,
        "resume_run_dir": resume_run_dir or None,
        "training_profile": training_profile,
        "actor_requires_positive_reward": (
            training_profile in reward_gated_profiles
        ),
        "actor_positive_reward_advantages_only": (
            training_profile in positive_advantage_profiles
        ),
        "actor_reward_threshold": (
            0.999 if training_profile in perfect_fidelity_profiles else 0.0
        ),
        "summary_only_kl_loss": training_profile in summary_only_kl_profiles,
        "summary_fidelity_auxiliary_coefficient": (
            0.25 if training_profile in summary_auxiliary_profiles else 0.0
        ),
        "summary_token_credit_coefficient": (
            profile_summary_token_credit_coefficient
        ),
        "post_coverage_tail_token_credit": (
            -0.02 if training_profile in coverage_stop_profiles else 0.0
        ),
        "maximum_post_coverage_tail_mass": (
            0.5 if training_profile in coverage_stop_profiles else 0.0
        ),
        "negative_event_prefix_fraction": (
            profile_negative_event_prefix_fraction
        ),
        "maximum_negative_event_prefix_tokens": (
            profile_maximum_negative_event_prefix_tokens
        ),
        "negative_event_prefix_markers": (
            profile_negative_event_prefix_markers
        ),
        "summary_reward_mode": (
            "ordered_plan_dense_failure_fidelity"
            if training_profile in dense_failure_fidelity_profiles
            else (
                "ordered_plan_fidelity"
                if training_profile in fidelity_reward_profiles
                else "none"
            )
        ),
        "summary_reward_aggregation": (
            "minimum" if training_profile in fidelity_reward_profiles else None
        ),
        "rollout_batch_size": rollout_batch_size,
        "max_tokens_per_gpu": max_tokens_per_gpu,
        "actor_lr": actor_lr,
        "critic_lr": critic_lr,
        "kl_loss_coef": kl_loss_coef,
        "kl_loss_type": kl_loss_type,
        "rollout_seed": rollout_seed,
        "deterministic_rollout": deterministic_rollout,
        "deterministic_training": deterministic_training,
        "max_run_seconds": max_run_seconds,
        "timed_out": timed_out,
        "slime_commit": SLIME_COMMIT,
        "megatron_commit": MEGATRON_COMMIT,
        "base_image": SLIME_IMAGE,
        "modal_task_id": os.environ.get("MODAL_TASK_ID"),
        "elapsed_seconds": time.monotonic() - started_clock,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(f"{run_dir}/status.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    results.commit()
    print(json.dumps(payload, indent=2, sort_keys=True))
    if completed.returncode != 0:
        raise RuntimeError(f"one-batch slime run failed; inspect {log_path}")
    return payload


@app.function(image=image, timeout=15 * 60, volumes={"/results": results})
def audit_one_batch(
    run_dir: str = "",
    rollout_id: int = 0,
    arm: str = "full",
    expect_actor_skipped: bool = False,
) -> dict:
    import json
    import os
    import subprocess

    if not run_dir:
        with open("/results/latest_run.json", "r", encoding="utf-8") as handle:
            run_dir = str(json.load(handle)["run_dir"])
    normalized_run_dir = os.path.normpath(run_dir)
    if not normalized_run_dir.startswith("/results/runs/"):
        raise ValueError(f"audit run_dir must be under /results/runs: {run_dir!r}")
    run_dir = normalized_run_dir
    checkpoint_dir = f"{run_dir}/checkpoints"
    if rollout_id < 0:
        raise ValueError("rollout_id cannot be negative")
    if arm not in {"full", "summary_loss_masked", "stitched_bootstrap"}:
        raise ValueError(f"unknown audit arm: {arm!r}")
    with open(f"{run_dir}/run_manifest.json", "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    expected_critic_updates = int(manifest.get("effective_num_rollout", manifest["environment"]["NUM_ROLLOUT"])) * int(
        manifest.get("expected_critic_updates_per_rollout", 2)
    )
    audit_path = f"{run_dir}/e2e_audit_{rollout_id}.json"
    audit_log_path = f"{run_dir}/e2e_audit_{rollout_id}.log"
    if expect_actor_skipped:
        if not manifest.get("actor_requires_positive_reward"):
            raise ValueError(
                "expect_actor_skipped requires an actor reward-gated run manifest"
            )
        command = [
            NATIVE_PYTHON,
            "/workspace/compactionrl-repro/scripts/audit_reward_gated_skip.py",
            "--run-manifest",
            f"{run_dir}/run_manifest.json",
            "--training-curve",
            f"{run_dir}/training_curve.json",
            "--value-diagnostics",
            f"{run_dir}/value_diagnostics.json",
            "--rollout-dump",
            f"{checkpoint_dir}/rollout_{rollout_id}.pt",
            "--grad-norm-glob",
            f"{checkpoint_dir}/grad_norm_*_{rollout_id}_*.pt",
            "--checkpoint-dir",
            checkpoint_dir,
            "--train-log",
            f"{run_dir}/train.log",
            "--rollout-id",
            str(rollout_id),
            "--expected-critic-updates",
            str(expected_critic_updates),
            "--output",
            audit_path,
        ]
    else:
        command = [
            NATIVE_PYTHON,
            "/workspace/compactionrl-repro/scripts/audit_slime_e2e.py",
            "--rollout-dump",
            f"{checkpoint_dir}/rollout_{rollout_id}.pt",
            "--train-dump",
            f"{checkpoint_dir}/train_{rollout_id}_rank_0.pt",
            "--grad-norm-glob",
            f"{checkpoint_dir}/grad_norm_*_{rollout_id}_*.pt",
            "--checkpoint-dir",
            checkpoint_dir,
            "--output",
            audit_path,
            "--train-log",
            f"{run_dir}/train.log",
            "--expected-critic-updates",
            str(expected_critic_updates),
            "--summary-mode",
            "masked" if arm == "summary_loss_masked" else "full",
        ]
        if arm == "stitched_bootstrap":
            command.extend(
                [
                    "--value-target-mode",
                    "stitched_bootstrap",
                    "--correction-mode",
                    "tokenwise_lambda",
                ]
            )
        if manifest.get("deterministic_rollout"):
            command.append("--expected-deterministic-sampling")
        if manifest.get("deterministic_training"):
            command.append("--expected-deterministic-training")
        if manifest.get("actor_positive_reward_advantages_only"):
            command.append("--actor-positive-reward-advantages-only")
            command.extend(
                [
                    "--actor-reward-threshold",
                    str(manifest.get("actor_reward_threshold", 0.0)),
                ]
            )
        if manifest.get("summary_only_kl_loss"):
            command.append("--summary-only-kl-loss")
        if float(manifest.get("summary_fidelity_auxiliary_coefficient", 0.0)) > 0:
            command.extend(
                [
                    "--summary-fidelity-auxiliary-coefficient",
                    str(manifest["summary_fidelity_auxiliary_coefficient"]),
                ]
            )
        if float(manifest.get("summary_token_credit_coefficient", 0.0)) > 0:
            command.extend(
                [
                    "--summary-token-credit-coefficient",
                    str(manifest["summary_token_credit_coefficient"]),
                ]
            )
    environment = {
        **__import__("os").environ,
        "PYTHONPATH": "/workspace/compactionrl-repro/src:/workspace/compactionrl-repro",
    }
    with open(audit_log_path, "w", encoding="utf-8") as log:
        completed = subprocess.run(
            command,
            text=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=environment,
        )
    results.commit()
    if not __import__("os").path.exists(audit_path):
        raise RuntimeError(f"E2E audit produced no report; inspect {audit_log_path}")
    with open(audit_path, "r", encoding="utf-8") as handle:
        report = json.load(handle)
    print(json.dumps(report, indent=2, sort_keys=True))
    if completed.returncode != 0 or not report.get("passed"):
        raise RuntimeError(f"E2E audit failed; inspect {audit_path} and {audit_log_path}")
    return report


@app.function(image=image, timeout=15 * 60, volumes={"/results": results})
def trace_one_batch(run_dir: str = "") -> dict:
    import json
    import os
    import subprocess

    if not run_dir:
        with open("/results/latest_run.json", "r", encoding="utf-8") as handle:
            run_dir = str(json.load(handle)["run_dir"])
    run_dir = os.path.normpath(run_dir)
    if not run_dir.startswith("/results/runs/"):
        raise ValueError(f"trace run_dir must be under /results/runs: {run_dir!r}")
    output_path = f"{run_dir}/rollout_trace.json"
    environment = {
        **os.environ,
        "PYTHONPATH": "/workspace/compactionrl-repro/src:/workspace/compactionrl-repro",
    }
    completed = subprocess.run(
        [
            NATIVE_PYTHON,
            "/workspace/compactionrl-repro/scripts/export_rollout_trace.py",
            "--rollout-dump",
            f"{run_dir}/checkpoints/rollout_0.pt",
            "--output",
            output_path,
        ],
        text=True,
        env=environment,
    )
    results.commit()
    if completed.returncode != 0:
        raise RuntimeError(f"rollout trace export failed with return code {completed.returncode}")
    with open(output_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


@app.function(image=image, timeout=15 * 60, volumes={"/results": results})
def trace_evaluation(eval_dir: str) -> dict:
    """Export readable responses and summary-quality metrics for an evaluation."""
    import json
    import os
    import subprocess

    eval_dir = os.path.normpath(eval_dir)
    if not eval_dir.startswith("/results/evaluations/"):
        raise ValueError(f"eval_dir must be under /results/evaluations: {eval_dir!r}")
    output_path = f"{eval_dir}/eval_trace.json"
    trace_log_path = f"{eval_dir}/eval_trace.log"
    quality_path = f"{eval_dir}/summary_quality.json"
    quality_log_path = f"{eval_dir}/summary_quality.log"
    environment = {
        **os.environ,
        "PYTHONPATH": "/workspace/compactionrl-repro/src:/workspace/compactionrl-repro",
    }
    with open(trace_log_path, "w", encoding="utf-8") as trace_log:
        completed = subprocess.run(
            [
                NATIVE_PYTHON,
                "/workspace/compactionrl-repro/scripts/export_rollout_trace.py",
                "--rollout-dump",
                f"{eval_dir}/rollout_eval_0.pt",
                "--output",
                output_path,
            ],
            text=True,
            stdout=trace_log,
            stderr=subprocess.STDOUT,
            env=environment,
        )
    if completed.returncode != 0 or not os.path.exists(output_path):
        results.commit()
        raise RuntimeError("evaluation trace export failed")
    with open(quality_log_path, "w", encoding="utf-8") as quality_log:
        quality_completed = subprocess.run(
            [
                NATIVE_PYTHON,
                "/workspace/compactionrl-repro/scripts/analyze_summary_quality.py",
                "--trace",
                output_path,
                "--output",
                quality_path,
            ],
            text=True,
            stdout=quality_log,
            stderr=subprocess.STDOUT,
            env=environment,
        )
    results.commit()
    if quality_completed.returncode != 0 or not os.path.exists(quality_path):
        raise RuntimeError("evaluation summary-quality analysis failed")
    with open(quality_path, "r", encoding="utf-8") as handle:
        quality = json.load(handle)
    return {
        "passed": True,
        "eval_dir": eval_dir,
        "eval_trace": output_path,
        "summary_quality": quality_path,
        "logical_rollouts": quality["logical_rollouts"],
        "summaries": quality["summaries"],
        "micro_milestone_recall": quality["micro_milestone_recall"],
        "invented_plan_token_rate": quality["invented_plan_token_rate"],
        "repeated_plan_token_rate": quality["repeated_plan_token_rate"],
    }


@app.function(image=image, timeout=15 * 60, volumes={"/results": results})
def summarize_curve(run_dir: str = "", arm: str = "full") -> dict:
    import json
    import os
    import subprocess

    if not run_dir:
        with open("/results/latest_run.json", "r", encoding="utf-8") as handle:
            run_dir = str(json.load(handle)["run_dir"])
    run_dir = os.path.normpath(run_dir)
    if not run_dir.startswith("/results/runs/"):
        raise ValueError(f"curve run_dir must be under /results/runs: {run_dir!r}")
    if arm not in {"full", "summary_loss_masked", "stitched_bootstrap"}:
        raise ValueError(f"unknown curve arm: {arm!r}")
    output_path = f"{run_dir}/training_curve.json"
    with open(f"{run_dir}/run_manifest.json", "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    actor_reward_threshold = float(manifest.get("actor_reward_threshold", 0.0))
    environment = {
        **os.environ,
        "PYTHONPATH": "/workspace/compactionrl-repro/src:/workspace/compactionrl-repro",
    }
    completed = subprocess.run(
        [
            NATIVE_PYTHON,
            "/workspace/compactionrl-repro/scripts/summarize_training_curve.py",
            "--rollout-glob",
            f"{run_dir}/checkpoints/rollout_*.pt",
            "--arm",
            arm,
            "--actor-reward-threshold",
            str(actor_reward_threshold),
            "--output",
            output_path,
        ],
        text=True,
        env=environment,
    )
    results.commit()
    if completed.returncode != 0:
        raise RuntimeError(f"curve summary failed with return code {completed.returncode}")
    with open(output_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


@app.function(image=image, timeout=15 * 60, volumes={"/results": results})
def summarize_value(run_dir: str = "", critic_only_steps: int = 50) -> dict:
    """Persist critic LR, gradient, loss, and explained-variance diagnostics."""
    import json
    import os
    import subprocess

    if not run_dir:
        with open("/results/latest_run.json", "r", encoding="utf-8") as handle:
            run_dir = str(json.load(handle)["run_dir"])
    run_dir = os.path.normpath(run_dir)
    if not run_dir.startswith("/results/runs/"):
        raise ValueError(f"value diagnostics run_dir must be under /results/runs: {run_dir!r}")
    if critic_only_steps < 0:
        raise ValueError("critic_only_steps cannot be negative")
    output_path = f"{run_dir}/value_diagnostics.json"
    with open(f"{run_dir}/run_manifest.json", "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    kl_loss_coefficient = float(manifest.get("kl_loss_coef", 0.0))
    environment = {
        **os.environ,
        "PYTHONPATH": "/workspace/compactionrl-repro/src:/workspace/compactionrl-repro",
    }
    command = [
        NATIVE_PYTHON,
        "/workspace/compactionrl-repro/scripts/summarize_value_diagnostics.py",
        "--train-log",
        f"run={run_dir}/train.log",
        "--critic-only-steps",
        str(critic_only_steps),
        "--output",
        output_path,
    ]
    if kl_loss_coefficient > 0:
        command.extend(
            ["--expected-kl-loss-coefficient", str(kl_loss_coefficient)]
        )
    completed = subprocess.run(
        command,
        text=True,
        env=environment,
    )
    results.commit()
    if completed.returncode != 0:
        raise RuntimeError(
            f"value diagnostics failed with return code {completed.returncode}"
        )
    with open(output_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


@app.function(image=image, timeout=15 * 60, volumes={"/results": results})
def compare_rollout_streams(
    base_run_dir: str,
    candidate_run_dir: str,
    require_trajectory_match: bool = False,
    allow_base_superset: bool = False,
    allow_base_contiguous_subset: bool = False,
) -> dict:
    """Compare sampled tasks and, optionally, exact saved trajectories."""
    import json
    import os
    import subprocess

    run_dirs = [os.path.normpath(path) for path in (base_run_dir, candidate_run_dir)]
    if any(not path.startswith("/results/runs/") for path in run_dirs):
        raise ValueError("both rollout comparison paths must be under /results/runs")
    output_path = f"{run_dirs[1]}/rollout_stream_comparison.json"
    environment = {
        **os.environ,
        "PYTHONPATH": "/workspace/compactionrl-repro/src:/workspace/compactionrl-repro",
    }
    command = [
            NATIVE_PYTHON,
            "/workspace/compactionrl-repro/scripts/compare_rollout_streams.py",
            "--base-rollout-glob",
            f"{run_dirs[0]}/checkpoints/rollout_*.pt",
            "--candidate-rollout-glob",
            f"{run_dirs[1]}/checkpoints/rollout_*.pt",
            "--output",
            output_path,
        ]
    if require_trajectory_match:
        command.append("--require-trajectory-match")
    if allow_base_superset:
        command.append("--allow-base-superset")
    if allow_base_contiguous_subset:
        command.append("--allow-base-contiguous-subset")
    completed = subprocess.run(
        command,
        text=True,
        env=environment,
    )
    results.commit()
    if not os.path.exists(output_path):
        raise RuntimeError("rollout stream comparison produced no report")
    with open(output_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if completed.returncode != 0 or not payload.get("all_task_streams_match"):
        mismatch = (
            "rollout trajectories differ"
            if require_trajectory_match and payload.get("all_task_streams_match")
            else "rollout task streams differ"
        )
        raise RuntimeError(f"{mismatch}; inspect {output_path}")
    return payload


@app.function(image=image, timeout=15 * 60, volumes={"/results": results})
def audit_actor_routing_intervention(
    control_run_dir: str,
    candidate_run_dir: str,
    rollout_id: int,
) -> dict:
    """Prove that paired dense runs differ only in actor advantage routing."""
    import json
    import os
    import subprocess

    run_dirs = [os.path.normpath(control_run_dir), os.path.normpath(candidate_run_dir)]
    if any(not path.startswith("/results/runs/") for path in run_dirs):
        raise ValueError("actor-routing comparison run dirs must be under /results/runs")
    if rollout_id < 0:
        raise ValueError("actor-routing comparison rollout_id cannot be negative")
    output_path = (
        f"{run_dirs[1]}/actor_routing_intervention_audit_{rollout_id}.json"
    )
    with open(f"{run_dirs[0]}/run_manifest.json", "r", encoding="utf-8") as handle:
        control_manifest = json.load(handle)
    with open(f"{run_dirs[1]}/run_manifest.json", "r", encoding="utf-8") as handle:
        candidate_manifest = json.load(handle)
    command = [
        NATIVE_PYTHON,
        "/workspace/compactionrl-repro/scripts/audit_actor_routing_intervention.py",
        "--control-rollout-dump",
        f"{run_dirs[0]}/checkpoints/rollout_{rollout_id}.pt",
        "--candidate-rollout-dump",
        f"{run_dirs[1]}/checkpoints/rollout_{rollout_id}.pt",
        "--control-train-dump",
        f"{run_dirs[0]}/checkpoints/train_{rollout_id}_rank_0.pt",
        "--candidate-train-dump",
        f"{run_dirs[1]}/checkpoints/train_{rollout_id}_rank_0.pt",
        "--candidate-reward-threshold",
        str(candidate_manifest.get("actor_reward_threshold", 0.0)),
        "--output",
        output_path,
    ]
    if control_manifest.get("actor_positive_reward_advantages_only"):
        command.extend(
            [
                "--control-reward-threshold",
                str(control_manifest.get("actor_reward_threshold", 0.0)),
            ]
        )
    completed = subprocess.run(
        command,
        text=True,
        env={
            **os.environ,
            "PYTHONPATH": "/workspace/compactionrl-repro/src:/workspace/compactionrl-repro",
        },
    )
    results.commit()
    if not os.path.exists(output_path):
        raise RuntimeError("actor-routing intervention audit produced no report")
    with open(output_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if completed.returncode != 0 or not payload.get("passed"):
        raise RuntimeError(f"actor-routing intervention audit failed: {output_path}")
    return payload


@app.function(image=image, timeout=15 * 60, volumes={"/results": results})
def audit_summary_kl_intervention(
    control_run_dir: str,
    candidate_run_dir: str,
    rollout_id: int,
) -> dict:
    """Prove that a paired update adds only the summary reference-KL mask."""
    import json
    import os
    import subprocess

    run_dirs = [os.path.normpath(control_run_dir), os.path.normpath(candidate_run_dir)]
    if any(not path.startswith("/results/runs/") for path in run_dirs):
        raise ValueError("summary-KL comparison run dirs must be under /results/runs")
    if rollout_id < 0:
        raise ValueError("summary-KL comparison rollout_id cannot be negative")
    output_path = f"{run_dirs[1]}/summary_kl_intervention_audit_{rollout_id}.json"
    command = [
        NATIVE_PYTHON,
        "/workspace/compactionrl-repro/scripts/audit_summary_kl_intervention.py",
        "--control-rollout-dump",
        f"{run_dirs[0]}/checkpoints/rollout_{rollout_id}.pt",
        "--candidate-rollout-dump",
        f"{run_dirs[1]}/checkpoints/rollout_{rollout_id}.pt",
        "--control-train-dump",
        f"{run_dirs[0]}/checkpoints/train_{rollout_id}_rank_0.pt",
        "--candidate-train-dump",
        f"{run_dirs[1]}/checkpoints/train_{rollout_id}_rank_0.pt",
        "--output",
        output_path,
    ]
    completed = subprocess.run(
        command,
        text=True,
        env={
            **os.environ,
            "PYTHONPATH": "/workspace/compactionrl-repro/src:/workspace/compactionrl-repro",
        },
    )
    results.commit()
    if not os.path.exists(output_path):
        raise RuntimeError("summary-KL intervention audit produced no report")
    with open(output_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if completed.returncode != 0 or not payload.get("passed"):
        raise RuntimeError(f"summary-KL intervention audit failed: {output_path}")
    return payload


@app.function(image=image, timeout=15 * 60, volumes={"/results": results})
def summarize_actor_advantages(run_dir: str) -> dict:
    """Partition actor advantage mass by positive versus zero raw reward."""
    import json
    import os
    import subprocess

    run_dir = os.path.normpath(run_dir)
    if not run_dir.startswith("/results/runs/"):
        raise ValueError("actor-advantage run_dir must be under /results/runs")
    output_path = f"{run_dir}/actor_advantage_by_reward.json"
    completed = subprocess.run(
        [
            NATIVE_PYTHON,
            "/workspace/compactionrl-repro/scripts/analyze_actor_advantages.py",
            "--train-glob",
            f"{run_dir}/checkpoints/train_*_rank_*.pt",
            "--output",
            output_path,
        ],
        text=True,
        env={
            **os.environ,
            "PYTHONPATH": "/workspace/compactionrl-repro/src:/workspace/compactionrl-repro",
        },
    )
    results.commit()
    if completed.returncode != 0 or not os.path.exists(output_path):
        raise RuntimeError("actor advantage analysis failed")
    with open(output_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


@app.function(image=image, timeout=15 * 60, volumes={"/results": results})
def analyze_token_credit_counterfactuals(
    run_dir: str,
    rollout_id: int,
) -> dict:
    """Decompose saved task advantage and token-local auxiliary mass."""
    import json
    import os
    import subprocess

    run_dir = os.path.normpath(run_dir)
    if not run_dir.startswith("/results/runs/"):
        raise ValueError("token-credit run_dir must be under /results/runs")
    if rollout_id < 0:
        raise ValueError("token-credit rollout_id cannot be negative")
    output_path = f"{run_dir}/token_credit_counterfactuals_{rollout_id}.json"
    completed = subprocess.run(
        [
            NATIVE_PYTHON,
            "/workspace/compactionrl-repro/scripts/analyze_token_credit_counterfactuals.py",
            "--train-dump",
            f"{run_dir}/checkpoints/train_{rollout_id}_rank_0.pt",
            "--output",
            output_path,
            "--current-coefficient",
            "0.25",
        ],
        text=True,
        env={
            **os.environ,
            "PYTHONPATH": "/workspace/compactionrl-repro/src:/workspace/compactionrl-repro",
        },
    )
    results.commit()
    if completed.returncode != 0 or not os.path.exists(output_path):
        raise RuntimeError("token-credit counterfactual analysis failed")
    with open(output_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


@app.function(image=image, timeout=15 * 60, volumes={"/results": results})
def analyze_causal_prefix_counterfactual(
    run_dir: str,
    rollout_id: int,
) -> dict:
    """Join Phase-17 exact prefix positions to saved actor advantages."""

    import json
    import os
    import subprocess

    run_dir = os.path.normpath(run_dir)
    if not run_dir.startswith("/results/runs/"):
        raise ValueError("causal-prefix run_dir must be under /results/runs")
    if rollout_id < 0:
        raise ValueError("causal-prefix rollout_id cannot be negative")
    output_path = f"{run_dir}/causal_prefix_counterfactual_{rollout_id}.json"
    completed = subprocess.run(
        [
            NATIVE_PYTHON,
            "/workspace/compactionrl-repro/scripts/"
            "analyze_causal_prefix_counterfactual.py",
            "--train-dump",
            f"{run_dir}/checkpoints/train_{rollout_id}_rank_0.pt",
            "--audit",
            f"{run_dir}/token_credit_rollout_audit_{rollout_id}.json",
            "--output",
            output_path,
            "--coefficient",
            "0.125",
        ],
        text=True,
        env={
            **os.environ,
            "PYTHONPATH": (
                "/workspace/compactionrl-repro/src:"
                "/workspace/compactionrl-repro"
            ),
        },
    )
    results.commit()
    if completed.returncode != 0 or not os.path.exists(output_path):
        raise RuntimeError("causal-prefix counterfactual analysis failed")
    with open(output_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


@app.function(image=image, timeout=15 * 60, volumes={"/results": results})
def audit_fidelity_rewards(run_dir: str) -> dict:
    """Reconstruct every fidelity-shaped reward from sampled summaries."""
    import json
    import os
    import subprocess

    run_dir = os.path.normpath(run_dir)
    if not run_dir.startswith("/results/runs/"):
        raise ValueError("fidelity-reward run_dir must be under /results/runs")
    output_path = f"{run_dir}/fidelity_reward_audit.json"
    completed = subprocess.run(
        [
            NATIVE_PYTHON,
            "/workspace/compactionrl-repro/scripts/audit_fidelity_rewards.py",
            "--rollout-glob",
            f"{run_dir}/checkpoints/rollout_*.pt",
            "--output",
            output_path,
        ],
        text=True,
        env={
            **os.environ,
            "PYTHONPATH": "/workspace/compactionrl-repro/src:/workspace/compactionrl-repro",
        },
    )
    results.commit()
    if not os.path.exists(output_path):
        raise RuntimeError("fidelity reward audit produced no report")
    with open(output_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if completed.returncode != 0 or not payload.get("passed"):
        raise RuntimeError("fidelity reward audit failed")
    return payload


@app.function(
    image=image,
    timeout=15 * 60,
    volumes={"/models": models, "/results": results},
)
def audit_token_credit_rollout(run_dir: str, rollout_id: int) -> dict:
    """Audit Phase-14 occurrence credit without requiring a completed update."""

    import json
    import os
    import subprocess

    run_dir = os.path.normpath(run_dir)
    if not run_dir.startswith("/results/runs/"):
        raise ValueError("token-credit audit run_dir must be under /results/runs")
    if rollout_id < 0:
        raise ValueError("token-credit audit rollout_id cannot be negative")
    output_path = f"{run_dir}/token_credit_rollout_audit_{rollout_id}.json"
    completed = subprocess.run(
        [
            NATIVE_PYTHON,
            "/workspace/compactionrl-repro/scripts/audit_token_credit_rollout.py",
            "--rollout-dump",
            f"{run_dir}/checkpoints/rollout_{rollout_id}.pt",
            "--output",
            output_path,
            "--tokenizer-path",
            "/models/Qwen2.5-0.5B-Instruct",
        ],
        text=True,
        env={
            **os.environ,
            "PYTHONPATH": (
                "/workspace/compactionrl-repro/src:"
                "/workspace/compactionrl-repro"
            ),
        },
    )
    results.commit()
    if completed.returncode != 0 or not os.path.exists(output_path):
        raise RuntimeError("token-credit rollout audit failed")
    with open(output_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


@app.function(image=image, timeout=15 * 60, volumes={"/results": results})
def finalize_phase11_stage2a_gate(
    run_result: dict,
    curve: dict,
    value: dict,
    fidelity: dict,
    e2e: dict,
    trajectories: dict,
    strict_intervention: dict,
) -> dict:
    """Persist one fail-closed Stage-2a decision next to the candidate run."""
    import json
    import os
    import sys

    sys.path[:0] = [
        "/workspace/compactionrl-repro",
        "/workspace/compactionrl-repro/src",
    ]
    from scripts.audit_phase11_training_gate import audit_stage2a_gate

    run_dir = os.path.normpath(str(run_result.get("run_dir", "")))
    if not run_dir.startswith("/results/runs/"):
        raise ValueError("Phase-11 Stage-2a run must be under /results/runs")
    report = audit_stage2a_gate(
        run_result,
        curve,
        value,
        fidelity,
        e2e,
        trajectories,
        strict_intervention,
    )
    output_path = f"{run_dir}/phase11_stage2a_gate.json"
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    results.commit()
    if not report["passed"]:
        raise RuntimeError(f"Phase-11 Stage-2a gate failed; inspect {output_path}")
    return report


@app.function(image=image, timeout=15 * 60, volumes={"/results": results})
def finalize_phase11_stage2b_gate(
    run_result: dict,
    curve: dict,
    value: dict,
    fidelity: dict,
    e2e: dict,
    task_stream: dict,
) -> dict:
    """Persist the fail-closed exact-resume decision through update 35."""
    import json
    import os
    import sys

    sys.path[:0] = [
        "/workspace/compactionrl-repro",
        "/workspace/compactionrl-repro/src",
    ]
    from scripts.audit_phase11_training_gate import audit_stage2b_gate

    run_dir = os.path.normpath(str(run_result.get("run_dir", "")))
    if not run_dir.startswith("/results/runs/"):
        raise ValueError("Phase-11 Stage-2b run must be under /results/runs")
    report = audit_stage2b_gate(
        run_result,
        curve,
        value,
        fidelity,
        e2e,
        task_stream,
    )
    output_path = f"{run_dir}/phase11_stage2b_gate.json"
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    results.commit()
    if not report["passed"]:
        raise RuntimeError(f"Phase-11 Stage-2b gate failed; inspect {output_path}")
    return report


@app.function(image=image, timeout=15 * 60, volumes={"/results": results})
def finalize_phase11_stage2a_gate_from_artifacts(run_dir: str) -> dict:
    """Recompose a Stage-2a gate from already-persisted CPU audit artifacts."""
    import json
    import os
    import sys

    sys.path[:0] = [
        "/workspace/compactionrl-repro",
        "/workspace/compactionrl-repro/src",
    ]
    from scripts.audit_phase11_training_gate import audit_stage2a_gate

    run_dir = os.path.normpath(run_dir)
    if not run_dir.startswith("/results/runs/"):
        raise ValueError("Phase-11 Stage-2a run must be under /results/runs")

    def load(name: str) -> dict:
        with open(f"{run_dir}/{name}", "r", encoding="utf-8") as handle:
            return json.load(handle)

    report = audit_stage2a_gate(
        load("status.json"),
        load("training_curve.json"),
        load("value_diagnostics.json"),
        load("fidelity_reward_audit.json"),
        load("e2e_audit_12.json"),
        load("rollout_stream_comparison.json"),
        load("summary_kl_intervention_audit_12.json"),
    )
    output_path = f"{run_dir}/phase11_stage2a_gate.json"
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    results.commit()
    if not report["passed"]:
        raise RuntimeError(f"Phase-11 Stage-2a gate failed; inspect {output_path}")
    return report


@app.function(image=image, timeout=15 * 60, volumes={"/results": results})
def validate_phase11_stage2b_resume(run_dir: str) -> dict:
    """Check the audited update-12 checkpoint on CPU before allocating GPUs."""
    import json
    import os

    run_dir = os.path.normpath(run_dir)
    if not run_dir.startswith("/results/runs/"):
        raise ValueError("Phase-11 Stage-2b resume run must be under /results/runs")
    gate_path = f"{run_dir}/phase11_stage2a_gate.json"
    with open(gate_path, "r", encoding="utf-8") as handle:
        gate = json.load(handle)
    tracker_paths = {
        "actor": f"{run_dir}/checkpoints/latest_checkpointed_iteration.txt",
        "critic": f"{run_dir}/checkpoints/critic/latest_checkpointed_iteration.txt",
    }
    iterations = {}
    for role, path in tracker_paths.items():
        with open(path, "r", encoding="utf-8") as handle:
            iterations[role] = int(handle.read().strip())
    passed = (
        gate.get("passed") is True
        and gate.get("status") == "passed"
        and gate.get("candidate_run_dir") == run_dir
        and gate.get("strict_update12_tensor_audit_passed") is True
        and iterations == {"actor": 12, "critic": 12}
    )
    report = {
        "passed": passed,
        "run_dir": run_dir,
        "gate_path": gate_path,
        "checkpoint_iterations": iterations,
    }
    if not passed:
        raise RuntimeError(f"Phase-11 Stage-2b resume precheck failed: {report}")
    return report


@app.local_entrypoint()
def main(
    mode: str = "inspect",
    confirm: str = "",
    arm: str = "full",
    seed: int = 1234,
    num_rollout: int = 1,
    critic_only_steps: int = 50,
    run_dir: str = "",
    audit_rollout_id: int = 0,
    eval_dir: str = "",
    base_run_dir: str = "",
    resume_run_dir: str = "",
    warmstart_run_dir: str = "",
    warmstart_iteration: int = -1,
    training_profile: str = "phase1",
    max_tokens_per_gpu: int = 4096,
    actor_lr: float = 2.0e-6,
    critic_lr: float = 3.0e-6,
    kl_loss_coef: float = 0.0,
    kl_loss_type: str = "k3",
    deterministic_rollout: bool = False,
    deterministic_training: bool = False,
    rollout_seed: int = 42,
    checkpoint_run_dir: str = "",
    checkpoint_iteration: int = -1,
    split: str = "dev",
    num_tasks: int = 60,
    full_context: bool = False,
    plan_schema_hint: bool = False,
    plan_example_hint: bool = False,
    task_type: str = "",
    dataset_name: str = "synthetic",
    sft_num_epoch: int = 3,
    sft_batch_size: int = 8,
    sft_learning_rate: float = 2.0e-6,
    expect_actor_skipped: bool = False,
    rollout_batch_size: int = 8,
    max_run_seconds: int = 6 * 60 * 60,
    max_eval_seconds: int = 2 * 60 * 60,
) -> None:
    if mode == "inspect":
        print(inspect_image.remote())
        return
    if mode == "token-credit-preflight":
        print(inspect_token_credit_tokenizer.remote())
        return
    if mode == "audit":
        print(
            audit_one_batch.remote(
                run_dir=run_dir,
                rollout_id=audit_rollout_id,
                arm=arm,
                expect_actor_skipped=expect_actor_skipped,
            )
        )
        return
    if mode == "trace":
        print(trace_one_batch.remote(run_dir=run_dir))
        return
    if mode == "eval-trace":
        print(trace_evaluation.remote(eval_dir))
        return
    if mode == "curve":
        print(summarize_curve.remote(run_dir=run_dir, arm=arm))
        return
    if mode == "value":
        print(
            summarize_value.remote(
                run_dir=run_dir,
                critic_only_steps=critic_only_steps,
            )
        )
        return
    if mode == "compare-streams":
        print(compare_rollout_streams.remote(base_run_dir, run_dir))
        return
    if mode == "compare-trajectories":
        print(
            compare_rollout_streams.remote(
                base_run_dir,
                run_dir,
                require_trajectory_match=True,
                allow_base_superset=True,
            )
        )
        return
    if mode == "compare-actor-routing":
        print(
            audit_actor_routing_intervention.remote(
                base_run_dir,
                run_dir,
                audit_rollout_id,
            )
        )
        return
    if mode == "compare-summary-kl":
        print(
            audit_summary_kl_intervention.remote(
                base_run_dir,
                run_dir,
                audit_rollout_id,
            )
        )
        return
    if mode == "actor-advantage":
        print(summarize_actor_advantages.remote(run_dir))
        return
    if mode == "token-credit-counterfactual":
        print(
            analyze_token_credit_counterfactuals.remote(
                run_dir,
                audit_rollout_id,
            )
        )
        return
    if mode == "causal-prefix-counterfactual":
        print(
            analyze_causal_prefix_counterfactual.remote(
                run_dir,
                audit_rollout_id,
            )
        )
        return
    if mode == "reward-audit":
        print(audit_fidelity_rewards.remote(run_dir))
        return
    if mode == "phase14-rollout-audit":
        print(audit_token_credit_rollout.remote(run_dir, audit_rollout_id))
        return
    if mode == "phase11-finalize-stage2a":
        print(finalize_phase11_stage2a_gate_from_artifacts.remote(run_dir))
        return
    if (
        training_profile == "ordered_plan_phase11_summary_kl"
        and mode
        in {
            "experiment",
            "experiment-run-only",
            "phase11-stage2a",
            "phase11-stage2b",
        }
    ):
        # This executes in the local entrypoint before `.remote()`, so a hold
        # fails before Modal can allocate the 4xA10 function.
        validate_phase11_training_budget(
            seed=seed,
            rollout_seed=rollout_seed,
            num_rollout=num_rollout,
            critic_only_steps=critic_only_steps,
            rollout_batch_size=rollout_batch_size,
            max_run_seconds=max_run_seconds,
            actor_lr=actor_lr,
            critic_lr=critic_lr,
            kl_loss_coef=kl_loss_coef,
            kl_loss_type=kl_loss_type,
            max_tokens_per_gpu=max_tokens_per_gpu,
            resume_run_dir=resume_run_dir,
        )
    if (
        training_profile == "ordered_plan_phase12_summary_kl003"
        and mode in {"experiment", "experiment-run-only"}
    ):
        validate_phase12_training_budget(
            seed=seed,
            rollout_seed=rollout_seed,
            num_rollout=num_rollout,
            critic_only_steps=critic_only_steps,
            rollout_batch_size=rollout_batch_size,
            max_run_seconds=max_run_seconds,
            actor_lr=actor_lr,
            critic_lr=critic_lr,
            kl_loss_coef=kl_loss_coef,
            kl_loss_type=kl_loss_type,
            max_tokens_per_gpu=max_tokens_per_gpu,
            resume_run_dir=resume_run_dir,
        )
    if (
        training_profile == "ordered_plan_phase13_summary_aux"
        and mode in {"experiment", "experiment-run-only"}
    ):
        validate_phase13_training_budget(
            seed=seed,
            rollout_seed=rollout_seed,
            num_rollout=num_rollout,
            critic_only_steps=critic_only_steps,
            rollout_batch_size=rollout_batch_size,
            max_run_seconds=max_run_seconds,
            actor_lr=actor_lr,
            critic_lr=critic_lr,
            kl_loss_coef=kl_loss_coef,
            kl_loss_type=kl_loss_type,
            max_tokens_per_gpu=max_tokens_per_gpu,
            resume_run_dir=resume_run_dir,
        )
    if (
        training_profile == "ordered_plan_phase14_token_credit"
        and mode in {"experiment", "experiment-run-only"}
    ):
        validate_phase14_training_budget(
            seed=seed,
            rollout_seed=rollout_seed,
            deterministic_rollout=deterministic_rollout,
            deterministic_training=deterministic_training,
            num_rollout=num_rollout,
            critic_only_steps=critic_only_steps,
            rollout_batch_size=rollout_batch_size,
            max_run_seconds=max_run_seconds,
            actor_lr=actor_lr,
            critic_lr=critic_lr,
            kl_loss_coef=kl_loss_coef,
            kl_loss_type=kl_loss_type,
            max_tokens_per_gpu=max_tokens_per_gpu,
            resume_run_dir=resume_run_dir,
        )
    if (
        training_profile == "ordered_plan_phase15_token_credit_closure"
        and mode in {"experiment", "experiment-run-only"}
    ):
        validate_phase15_training_budget(
            seed=seed,
            rollout_seed=rollout_seed,
            deterministic_rollout=deterministic_rollout,
            deterministic_training=deterministic_training,
            num_rollout=num_rollout,
            critic_only_steps=critic_only_steps,
            rollout_batch_size=rollout_batch_size,
            max_run_seconds=max_run_seconds,
            actor_lr=actor_lr,
            critic_lr=critic_lr,
            kl_loss_coef=kl_loss_coef,
            kl_loss_type=kl_loss_type,
            max_tokens_per_gpu=max_tokens_per_gpu,
            resume_run_dir=resume_run_dir,
        )
    if (
        training_profile == "ordered_plan_phase16_coverage_stop"
        and mode in {"experiment", "experiment-run-only"}
    ):
        validate_phase16_training_budget(
            seed=seed,
            rollout_seed=rollout_seed,
            deterministic_rollout=deterministic_rollout,
            deterministic_training=deterministic_training,
            num_rollout=num_rollout,
            critic_only_steps=critic_only_steps,
            rollout_batch_size=rollout_batch_size,
            max_run_seconds=max_run_seconds,
            actor_lr=actor_lr,
            critic_lr=critic_lr,
            kl_loss_coef=kl_loss_coef,
            kl_loss_type=kl_loss_type,
            max_tokens_per_gpu=max_tokens_per_gpu,
            resume_run_dir=resume_run_dir,
        )
    if (
        training_profile == "ordered_plan_phase17_causal_prefix"
        and mode in {"experiment", "experiment-run-only"}
    ):
        validate_phase17_training_budget(
            seed=seed,
            rollout_seed=rollout_seed,
            deterministic_rollout=deterministic_rollout,
            deterministic_training=deterministic_training,
            num_rollout=num_rollout,
            critic_only_steps=critic_only_steps,
            rollout_batch_size=rollout_batch_size,
            max_run_seconds=max_run_seconds,
            actor_lr=actor_lr,
            critic_lr=critic_lr,
            kl_loss_coef=kl_loss_coef,
            kl_loss_type=kl_loss_type,
            max_tokens_per_gpu=max_tokens_per_gpu,
            resume_run_dir=resume_run_dir,
        )
    if mode == "evaluate" and is_phase11_candidate_evaluation(
        training_profile=training_profile,
        checkpoint_run_dir=checkpoint_run_dir,
    ):
        validate_phase11_evaluation_budget(
            checkpoint_run_dir=checkpoint_run_dir,
            checkpoint_iteration=checkpoint_iteration,
            arm=arm,
            split=split,
            num_tasks=num_tasks,
            deterministic_rollout=deterministic_rollout,
            rollout_seed=rollout_seed,
            full_context=full_context,
            plan_schema_hint=plan_schema_hint,
            plan_example_hint=plan_example_hint,
            task_type=task_type,
            dataset_name=dataset_name,
            max_eval_seconds=max_eval_seconds,
        )
    if mode == "evaluate" and training_profile == "ordered_plan_phase12_summary_kl003":
        validate_phase12_evaluation_budget(
            checkpoint_run_dir=checkpoint_run_dir,
            checkpoint_iteration=checkpoint_iteration,
            arm=arm,
            split=split,
            num_tasks=num_tasks,
            deterministic_rollout=deterministic_rollout,
            rollout_seed=rollout_seed,
            full_context=full_context,
            plan_schema_hint=plan_schema_hint,
            plan_example_hint=plan_example_hint,
            task_type=task_type,
            dataset_name=dataset_name,
            max_eval_seconds=max_eval_seconds,
        )
    if mode == "evaluate" and training_profile == "ordered_plan_phase13_summary_aux":
        validate_phase13_evaluation_budget(
            checkpoint_run_dir=checkpoint_run_dir,
            checkpoint_iteration=checkpoint_iteration,
            arm=arm,
            split=split,
            num_tasks=num_tasks,
            deterministic_rollout=deterministic_rollout,
            rollout_seed=rollout_seed,
            full_context=full_context,
            plan_schema_hint=plan_schema_hint,
            plan_example_hint=plan_example_hint,
            task_type=task_type,
            dataset_name=dataset_name,
            max_eval_seconds=max_eval_seconds,
        )
    if (
        mode == "evaluate"
        and training_profile == "ordered_plan_phase15_token_credit_closure"
    ):
        validate_phase15_evaluation_budget(
            checkpoint_run_dir=checkpoint_run_dir,
            checkpoint_iteration=checkpoint_iteration,
            arm=arm,
            split=split,
            num_tasks=num_tasks,
            deterministic_rollout=deterministic_rollout,
            rollout_seed=rollout_seed,
            full_context=full_context,
            plan_schema_hint=plan_schema_hint,
            plan_example_hint=plan_example_hint,
            task_type=task_type,
            dataset_name=dataset_name,
            max_eval_seconds=max_eval_seconds,
        )
    if mode == "evaluate" and training_profile == "ordered_plan_phase16_coverage_stop":
        validate_phase16_evaluation_budget(
            checkpoint_run_dir=checkpoint_run_dir,
            checkpoint_iteration=checkpoint_iteration,
            arm=arm,
            split=split,
            num_tasks=num_tasks,
            deterministic_rollout=deterministic_rollout,
            rollout_seed=rollout_seed,
            full_context=full_context,
            plan_schema_hint=plan_schema_hint,
            plan_example_hint=plan_example_hint,
            task_type=task_type,
            dataset_name=dataset_name,
            max_eval_seconds=max_eval_seconds,
        )
    if mode == "evaluate" and training_profile == "ordered_plan_phase17_causal_prefix":
        validate_phase17_evaluation_budget(
            checkpoint_run_dir=checkpoint_run_dir,
            checkpoint_iteration=checkpoint_iteration,
            arm=arm,
            split=split,
            num_tasks=num_tasks,
            deterministic_rollout=deterministic_rollout,
            rollout_seed=rollout_seed,
            full_context=full_context,
            plan_schema_hint=plan_schema_hint,
            plan_example_hint=plan_example_hint,
            task_type=task_type,
            dataset_name=dataset_name,
            max_eval_seconds=max_eval_seconds,
        )
    if confirm != GPU_CONFIRMATION:
        raise SystemExit(
            f"GPU mode requires --confirm {GPU_CONFIRMATION}; requested mode={mode!r}"
        )
    if mode == "prepare":
        print(prepare_model.remote())
    elif mode == "grammar-sft":
        identity = local_source_identity()
        print(
            run_plan_grammar_sft.remote(
                str(identity["commit"]),
                str(identity["source_tree_sha256"]),
                bool(identity["dirty"]),
                seed=seed,
                num_epoch=sft_num_epoch,
                batch_size=sft_batch_size,
                learning_rate=sft_learning_rate,
                deterministic_training=deterministic_training,
            )
        )
    elif mode == "probe":
        print(probe_policy.remote())
    elif mode == "one-batch":
        identity = local_source_identity()
        run_result = run_one_batch.remote(
            str(identity["commit"]),
            str(identity["source_tree_sha256"]),
            bool(identity["dirty"]),
            arm=arm,
            seed=seed,
            num_rollout=1,
            critic_only_steps=0,
            deterministic_rollout=deterministic_rollout,
            deterministic_training=deterministic_training,
            rollout_seed=rollout_seed,
            rollout_batch_size=rollout_batch_size,
            max_run_seconds=max_run_seconds,
        )
        print(run_result)
        print(audit_one_batch.remote(run_result["run_dir"], rollout_id=0, arm=arm))
    elif mode in {
        "experiment",
        "experiment-run-only",
        "phase11-stage2a",
        "phase11-stage2b",
    }:
        identity = local_source_identity()
        if mode == "phase11-stage2b":
            print(validate_phase11_stage2b_resume.remote(resume_run_dir))
        run_result = run_one_batch.remote(
            str(identity["commit"]),
            str(identity["source_tree_sha256"]),
            bool(identity["dirty"]),
            arm=arm,
            seed=seed,
            num_rollout=num_rollout,
            critic_only_steps=critic_only_steps,
            resume_run_dir=resume_run_dir,
            warmstart_run_dir=warmstart_run_dir,
            warmstart_iteration=warmstart_iteration,
            training_profile=training_profile,
            max_tokens_per_gpu=max_tokens_per_gpu,
            actor_lr=actor_lr,
            critic_lr=critic_lr,
            kl_loss_coef=kl_loss_coef,
            kl_loss_type=kl_loss_type,
            deterministic_rollout=deterministic_rollout,
            deterministic_training=deterministic_training,
            rollout_seed=rollout_seed,
            rollout_batch_size=rollout_batch_size,
            max_run_seconds=max_run_seconds,
        )
        print(run_result)
        curve_result = summarize_curve.remote(run_result["run_dir"], arm=arm)
        print(curve_result)
        diagnostic_critic_only_steps = (
            0 if mode == "phase11-stage2b" else critic_only_steps
        )
        if training_profile == "ordered_plan_phase12_summary_kl003":
            diagnostic_critic_only_steps = 0
        value_result = summarize_value.remote(
            run_result["run_dir"],
            critic_only_steps=diagnostic_critic_only_steps,
        )
        print(value_result)
        fidelity_result = None
        if training_profile in {
            "ordered_plan_phase7_fidelity_reward",
            "ordered_plan_phase8_dense_failure_fidelity",
            "ordered_plan_phase9_dense_signed",
            "ordered_plan_phase9_dense_positive_advantages",
            "ordered_plan_phase10_any_success",
            "ordered_plan_phase10_perfect_fidelity",
            "ordered_plan_phase11_summary_kl",
            "ordered_plan_phase12_summary_kl003",
            "ordered_plan_phase13_summary_aux",
            "ordered_plan_phase14_token_credit",
            "ordered_plan_phase15_token_credit_closure",
            "ordered_plan_phase16_coverage_stop",
            "ordered_plan_phase17_causal_prefix",
        }:
            fidelity_result = audit_fidelity_rewards.remote(run_result["run_dir"])
            print(fidelity_result)
        if mode in {"experiment", "phase11-stage2a", "phase11-stage2b"}:
            final_curve_row = next(
                (
                    row
                    for row in curve_result.get("curve", [])
                    if int(row.get("update", -1)) == num_rollout - 1
                ),
                None,
            )
            if final_curve_row is None:
                raise RuntimeError(
                    f"training curve is missing final update {num_rollout - 1}"
                )
            final_actor_was_reward_gated = (
                training_profile
                in {
                    "ordered_plan_phase2_reward_gated",
                    "ordered_plan_phase3_reward_gated",
                    "ordered_plan_phase4_reward_gated",
                    "ordered_plan_phase5_reward_gated",
                    "ordered_plan_phase5_positive_advantages",
                    "ordered_plan_phase6_reward_gated",
                    "ordered_plan_phase6_positive_advantages",
                    "ordered_plan_phase7_reward_gated",
                    "ordered_plan_phase7_fidelity_reward",
                    "ordered_plan_phase8_reward_gated",
                    "ordered_plan_phase8_dense_failure_fidelity",
                    "ordered_plan_phase9_dense_signed",
                    "ordered_plan_phase9_dense_positive_advantages",
                    "ordered_plan_phase10_any_success",
                    "ordered_plan_phase10_perfect_fidelity",
                    "ordered_plan_phase11_summary_kl",
                    "ordered_plan_phase12_summary_kl003",
                }
                and int(
                    final_curve_row.get("actor_eligible_logical_rollouts", -1)
                )
                == 0
            )
            e2e_result = audit_one_batch.remote(
                run_result["run_dir"],
                rollout_id=num_rollout - 1,
                arm=arm,
                expect_actor_skipped=final_actor_was_reward_gated,
            )
            print(e2e_result)
            if training_profile in {
                "ordered_plan_phase14_token_credit",
                "ordered_plan_phase15_token_credit_closure",
                "ordered_plan_phase16_coverage_stop",
                "ordered_plan_phase17_causal_prefix",
            }:
                print(
                    audit_token_credit_rollout.remote(
                        run_result["run_dir"],
                        rollout_id=num_rollout - 1,
                    )
                )
            if mode == "phase11-stage2a":
                if num_rollout != 13 or critic_only_steps != 12:
                    raise RuntimeError(
                        "phase11-stage2a requires num_rollout=13 and critic_only_steps=12"
                    )
                trajectory_audit = compare_rollout_streams.remote(
                    PHASE11_HISTORICAL_CONTROL_RUN_DIR,
                    run_result["run_dir"],
                    require_trajectory_match=True,
                    allow_base_superset=True,
                )
                print(trajectory_audit)
                strict_audit = audit_summary_kl_intervention.remote(
                    PHASE11_HISTORICAL_CONTROL_RUN_DIR,
                    run_result["run_dir"],
                    12,
                )
                print(strict_audit)
                if fidelity_result is None:
                    raise RuntimeError("Phase-11 Stage-2a fidelity audit is missing")
                print(
                    finalize_phase11_stage2a_gate.remote(
                        run_result,
                        curve_result,
                        value_result,
                        fidelity_result,
                        e2e_result,
                        trajectory_audit,
                        strict_audit,
                    )
                )
            elif mode == "phase11-stage2b":
                if num_rollout != 36 or critic_only_steps != 12:
                    raise RuntimeError(
                        "phase11-stage2b requires num_rollout=36 and critic_only_steps=12"
                    )
                task_stream_audit = compare_rollout_streams.remote(
                    PHASE11_HISTORICAL_CONTROL_RUN_DIR,
                    run_result["run_dir"],
                    allow_base_contiguous_subset=True,
                )
                print(task_stream_audit)
                if fidelity_result is None:
                    raise RuntimeError("Phase-11 Stage-2b fidelity audit is missing")
                print(
                    finalize_phase11_stage2b_gate.remote(
                        run_result,
                        curve_result,
                        value_result,
                        fidelity_result,
                        e2e_result,
                        task_stream_audit,
                    )
                )
    elif mode == "evaluate":
        identity = local_source_identity()
        print(
            evaluate_checkpoint.remote(
                str(identity["commit"]),
                str(identity["source_tree_sha256"]),
                bool(identity["dirty"]),
                checkpoint_run_dir=checkpoint_run_dir,
                checkpoint_iteration=checkpoint_iteration,
                arm=arm,
                split=split,
                num_tasks=num_tasks,
                deterministic_rollout=deterministic_rollout,
                rollout_seed=rollout_seed,
                full_context=full_context,
                plan_schema_hint=plan_schema_hint,
                plan_example_hint=plan_example_hint,
                task_type=task_type,
                dataset_name=dataset_name,
                max_eval_seconds=max_eval_seconds,
            )
        )
    else:
        raise SystemExit(f"unknown mode: {mode}")
