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

app = modal.App(APP_NAME)
models = modal.Volume.from_name("compactionrl-models", create_if_missing=True)
results = modal.Volume.from_name("compactionrl-results", create_if_missing=True)

image = (
    # Modal's legacy builder otherwise selects the image's Python 3.12 and
    # injects aiohttp 3.8.3, which cannot compile against CPython 3.12.
    modal.Image.from_registry("slimerl/slime:latest", add_python="3.11")
    .run_commands(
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


@app.function(image=image, gpu="A10:4", timeout=60 * 60, volumes={"/models": models, "/results": results})
def run_one_batch() -> dict:
    import json
    import os
    import subprocess
    from datetime import datetime, timezone

    run_dir = "/results/one_batch"
    log_path = f"{run_dir}/train.log"
    os.makedirs(run_dir, exist_ok=True)
    environment = os.environ.copy()
    environment.update(
        {
            "SLIME_ROOT": "/root/slime",
            "MEGATRON_ROOT": "/root/Megatron-LM",
            "HF_CHECKPOINT": "/models/Qwen2.5-0.5B-Instruct",
            "TORCH_DIST_CHECKPOINT": "/models/Qwen2.5-0.5B-Instruct_torch_dist",
            "SAVE_DIR": f"{run_dir}/checkpoints",
            "NUM_ROLLOUT": "1",
            "NUM_CRITIC_ONLY_STEPS": "0",
            "ROLLOUT_BATCH_SIZE": "4",
            "GLOBAL_BATCH_SIZE": "4",
            "SAVE_DEBUG_ROLLOUTS": "1",
            "SAVE_INTERVAL": "1",
            "TOTAL_GPUS": "4",
            "ACTOR_GPUS": "1",
            "ROLLOUT_GPUS": "2",
            "TENSOR_PARALLEL_SIZE": "1",
            "PYTHON_BIN": NATIVE_PYTHON,
            "RAY_BIN": NATIVE_RAY,
            "NCCL_NVLS_ENABLE": "0",
        }
    )
    command = ["bash", "/workspace/compactionrl-repro/integrations/slime/run_qwen25_05b_8gpu.sh"]
    try:
        with open(log_path, "w", encoding="utf-8") as log:
            completed = subprocess.run(
                command,
                text=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
            )
    finally:
        subprocess.run([NATIVE_RAY, "stop", "--force"], check=False)
        results.commit()

    payload = {
        "passed": completed.returncode == 0,
        "returncode": completed.returncode,
        "log_path": log_path,
        "run_dir": run_dir,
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
def audit_one_batch() -> dict:
    import json
    import subprocess

    run_dir = "/results/one_batch"
    checkpoint_dir = f"{run_dir}/checkpoints"
    audit_path = f"{run_dir}/e2e_audit.json"
    audit_log_path = f"{run_dir}/e2e_audit.log"
    command = [
        NATIVE_PYTHON,
        "/workspace/compactionrl-repro/scripts/audit_slime_e2e.py",
        "--rollout-dump",
        f"{checkpoint_dir}/rollout_0.pt",
        "--train-dump",
        f"{checkpoint_dir}/train_0_rank_0.pt",
        "--grad-norm-glob",
        f"{checkpoint_dir}/grad_norm_*_0_*.pt",
        "--checkpoint-dir",
        checkpoint_dir,
        "--output",
        audit_path,
    ]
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


@app.local_entrypoint()
def main(mode: str = "inspect", confirm: str = "") -> None:
    if mode == "inspect":
        print(inspect_image.remote())
        return
    if mode == "audit":
        print(audit_one_batch.remote())
        return
    if confirm != GPU_CONFIRMATION:
        raise SystemExit(
            f"GPU mode requires --confirm {GPU_CONFIRMATION}; requested mode={mode!r}"
        )
    if mode == "prepare":
        print(prepare_model.remote())
    elif mode == "one-batch":
        print(run_one_batch.remote())
        print(audit_one_batch.remote())
    else:
        raise SystemExit(f"unknown mode: {mode}")
