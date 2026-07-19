#!/usr/bin/env bash
# First live CompactionRL integration run on current THUDM/slime.
# Defaults to 8 GPUs (actor TP2 + critic TP2 + four rollout GPUs), but supports
# a 4-GPU actor1 + critic1 + rollout2 plumbing run via environment variables.
set -euo pipefail

REPRO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${SLIME_ROOT:?Set SLIME_ROOT to the pinned THUDM/slime checkout}"
: "${MEGATRON_ROOT:?Set MEGATRON_ROOT to the slime Megatron-LM checkout}"
: "${HF_CHECKPOINT:?Set HF_CHECKPOINT to Qwen2.5-0.5B-Instruct HF files}"
: "${TORCH_DIST_CHECKPOINT:?Set TORCH_DIST_CHECKPOINT to the converted torch_dist checkpoint}"

SAVE_DIR="${SAVE_DIR:-${REPRO_ROOT}/work/slime-checkpoints/qwen25-05b-compactionrl}"
NUM_ROLLOUT="${NUM_ROLLOUT:-1000}"
NUM_CRITIC_ONLY_STEPS="${NUM_CRITIC_ONLY_STEPS:-50}"
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-32}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-32}"
SAVE_DEBUG_ROLLOUTS="${SAVE_DEBUG_ROLLOUTS:-0}"
SAVE_INTERVAL="${SAVE_INTERVAL:-100}"
COMPACTIONRL_CONFIG_PATH="${COMPACTIONRL_CONFIG_PATH:-${REPRO_ROOT}/integrations/slime/compactionrl.yaml}"
LOAD_DIR="${LOAD_DIR:-}"
CRITIC_LOAD_DIR="${CRITIC_LOAD_DIR:-}"
WARMSTART_DIR="${WARMSTART_DIR:-}"
WARMSTART_ITERATION="${WARMSTART_ITERATION:--1}"
SEED="${SEED:-1234}"
ROLLOUT_SEED="${ROLLOUT_SEED:-42}"
DETERMINISTIC_ROLLOUT="${DETERMINISTIC_ROLLOUT:-0}"
DETERMINISTIC_TRAINING="${DETERMINISTIC_TRAINING:-0}"
PROMPT_DATA_PATH="${PROMPT_DATA_PATH:-${REPRO_ROOT}/data/synthetic/train.jsonl}"
ROLLOUT_MAX_CONTEXT_LEN="${ROLLOUT_MAX_CONTEXT_LEN:-1024}"
MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-4096}"
ACTOR_LR="${ACTOR_LR:-2e-6}"
CRITIC_LR="${CRITIC_LR:-3e-6}"
KL_LOSS_COEF="${KL_LOSS_COEF:-0.0}"
KL_LOSS_TYPE="${KL_LOSS_TYPE:-k3}"
TOTAL_GPUS="${TOTAL_GPUS:-8}"
ACTOR_GPUS="${ACTOR_GPUS:-2}"
ROLLOUT_GPUS="${ROLLOUT_GPUS:-4}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-${ACTOR_GPUS}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
RAY_BIN="${RAY_BIN:-ray}"

if (( 2 * ACTOR_GPUS + ROLLOUT_GPUS != TOTAL_GPUS )); then
  echo "GPU split must satisfy actor + critic + rollout = total" >&2
  exit 2
fi
if (( TENSOR_PARALLEL_SIZE != ACTOR_GPUS )); then
  echo "This integration requires actor/critic DP=1, so TP must equal actor GPUs" >&2
  exit 2
fi
if [[ "${DETERMINISTIC_ROLLOUT}" != "0" && "${DETERMINISTIC_ROLLOUT}" != "1" ]]; then
  echo "DETERMINISTIC_ROLLOUT must be 0 or 1" >&2
  exit 2
fi
if [[ "${DETERMINISTIC_TRAINING}" != "0" && "${DETERMINISTIC_TRAINING}" != "1" ]]; then
  echo "DETERMINISTIC_TRAINING must be 0 or 1" >&2
  exit 2
fi
if (( ROLLOUT_SEED < 0 )); then
  echo "ROLLOUT_SEED must be non-negative" >&2
  exit 2
fi
if [[ ! "${WARMSTART_ITERATION}" =~ ^-?[0-9]+$ ]] || (( WARMSTART_ITERATION < -1 )); then
  echo "WARMSTART_ITERATION must be -1 (latest) or non-negative" >&2
  exit 2
fi
case "${KL_LOSS_TYPE}" in
  k1|k2|k3|low_var_kl) ;;
  *)
    echo "KL_LOSS_TYPE must be one of k1, k2, k3, low_var_kl" >&2
    exit 2
    ;;
esac
KL_LOSS_ENABLED="$("${PYTHON_BIN}" -c 'import math, sys; value=float(sys.argv[1]); assert math.isfinite(value) and value >= 0; print(int(value > 0))' "${KL_LOSS_COEF}")" || {
  echo "KL_LOSS_COEF must be finite and non-negative" >&2
  exit 2
}

PINNED_COMMIT="$(tr -d '[:space:]' < "${REPRO_ROOT}/integrations/slime/UPSTREAM_PIN")"
ACTUAL_COMMIT="$(git -C "${SLIME_ROOT}" rev-parse HEAD)"
if [[ "${ACTUAL_COMMIT}" != "${PINNED_COMMIT}" ]]; then
  echo "slime commit mismatch: expected ${PINNED_COMMIT}, got ${ACTUAL_COMMIT}" >&2
  exit 2
fi

CRITIC_PATCH="${REPRO_ROOT}/integrations/slime/patches/compactionrl_critic.patch"
if git -C "${SLIME_ROOT}" apply --reverse --check "${CRITIC_PATCH}" >/dev/null 2>&1; then
  echo "CompactionRL critic patch already applied"
elif git -C "${SLIME_ROOT}" apply --check "${CRITIC_PATCH}"; then
  git -C "${SLIME_ROOT}" apply "${CRITIC_PATCH}"
else
  echo "CompactionRL critic patch does not apply cleanly to pinned slime" >&2
  exit 2
fi

source "${SLIME_ROOT}/scripts/models/qwen2.5-0.5B.sh"

CKPT_ARGS=(
  --hf-checkpoint "${HF_CHECKPOINT}"
  --ref-load "${TORCH_DIST_CHECKPOINT}"
  --save "${SAVE_DIR}"
  --save-interval "${SAVE_INTERVAL}"
)
if [[ -n "${WARMSTART_DIR}" && ( -n "${LOAD_DIR}" || -n "${CRITIC_LOAD_DIR}" ) ]]; then
  echo "WARMSTART_DIR is mutually exclusive with LOAD_DIR/CRITIC_LOAD_DIR" >&2
  exit 2
fi
if [[ -n "${LOAD_DIR}" || -n "${CRITIC_LOAD_DIR}" ]]; then
  if [[ -z "${LOAD_DIR}" || -z "${CRITIC_LOAD_DIR}" ]]; then
    echo "LOAD_DIR and CRITIC_LOAD_DIR must be set together" >&2
    exit 2
  fi
  for tracker in \
    "${LOAD_DIR}/latest_checkpointed_iteration.txt" \
    "${CRITIC_LOAD_DIR}/latest_checkpointed_iteration.txt"; do
    if [[ ! -f "${tracker}" ]]; then
      echo "resume checkpoint tracker missing: ${tracker}" >&2
      exit 2
    fi
  done
  ACTOR_ITERATION="$(tr -d '[:space:]' < "${LOAD_DIR}/latest_checkpointed_iteration.txt")"
  CRITIC_ITERATION="$(tr -d '[:space:]' < "${CRITIC_LOAD_DIR}/latest_checkpointed_iteration.txt")"
  if [[ "${ACTOR_ITERATION}" != "${CRITIC_ITERATION}" ]]; then
    echo "actor/critic resume iterations differ: ${ACTOR_ITERATION} != ${CRITIC_ITERATION}" >&2
    exit 2
  fi
  if (( ACTOR_ITERATION + 1 >= NUM_ROLLOUT )); then
    echo "resume iteration ${ACTOR_ITERATION} leaves no rollout before NUM_ROLLOUT=${NUM_ROLLOUT}" >&2
    exit 2
  fi
  # The resumed horizon can be longer than the run that produced the
  # checkpoint. Keep the loaded optimizer step, but let the current CLI define
  # the new scheduler horizon; otherwise Megatron rejects (for example) a
  # 52-rollout checkpoint resumed with --num-rollout 60.
  CKPT_ARGS+=(--load "${LOAD_DIR}" --override-opt-param-scheduler)
elif [[ -n "${WARMSTART_DIR}" ]]; then
  if [[ ! -f "${WARMSTART_DIR}/latest_checkpointed_iteration.txt" ]]; then
    echo "warm-start checkpoint tracker missing: ${WARMSTART_DIR}/latest_checkpointed_iteration.txt" >&2
    exit 2
  fi
  if (( WARMSTART_ITERATION >= 0 )) && [[ ! -d "${WARMSTART_DIR}/iter_$(printf '%07d' "${WARMSTART_ITERATION}")" ]]; then
    echo "warm-start iteration ${WARMSTART_ITERATION} is missing under ${WARMSTART_DIR}" >&2
    exit 2
  fi
  # Warm-start both roles from actor weights, but reset optimizer, RNG, and
  # rollout numbering. Pinned slime detects the actor LM-head/value-head shape
  # mismatch and reinitializes only the critic output layer after loading.
  CKPT_ARGS+=(
    --load "${WARMSTART_DIR}"
    --no-load-optim
    --no-load-rng
    --finetune
    --start-rollout-id 0
  )
  if (( WARMSTART_ITERATION >= 0 )); then
    CKPT_ARGS+=(--ckpt-step "${WARMSTART_ITERATION}")
  fi
fi

ROLLOUT_ARGS=(
  --prompt-data "${PROMPT_DATA_PATH}"
  --input-key prompt
  --label-key label
  --metadata-key metadata
  --apply-chat-template
  --rollout-shuffle
  --custom-generate-function-path integrations.slime.rollout.generate
  --custom-config-path "${COMPACTIONRL_CONFIG_PATH}"
  --num-rollout "${NUM_ROLLOUT}"
  --rollout-batch-size "${ROLLOUT_BATCH_SIZE}"
  --n-samples-per-prompt 1
  --rollout-max-context-len "${ROLLOUT_MAX_CONTEXT_LEN}"
  --rollout-max-response-len "${ROLLOUT_MAX_CONTEXT_LEN}"
  --rollout-temperature 1.0
  --rollout-top-p 1.0
  --global-batch-size "${GLOBAL_BATCH_SIZE}"
  --seed "${SEED}"
  --rollout-seed "${ROLLOUT_SEED}"
)
if [[ "${SAVE_DEBUG_ROLLOUTS}" == "1" ]]; then
  ROLLOUT_ARGS+=(--save-debug-rollout-data "${SAVE_DIR}/rollout_{rollout_id}.pt")
  ROLLOUT_ARGS+=(--save-debug-train-data "${SAVE_DIR}/train_{rollout_id}_rank_{rank}.pt")
  ROLLOUT_ARGS+=(--ci-save-grad-norm "${SAVE_DIR}/grad_norm_{role}_{rollout_id}_{step_id}.pt")
fi

# slime saves actor and critic sequentially. If both roles inherit the same
# --save directory, the critic overwrites the actor checkpoint at each save.
# Materialize role-specific paths so the root remains an actor-loadable model.
ROLE_CONFIG_PATH="${SAVE_DIR}/megatron_roles.generated.json"
CRITIC_SAVE_DIR="${SAVE_DIR}/critic"
mkdir -p "${SAVE_DIR}" "${CRITIC_SAVE_DIR}"
"${PYTHON_BIN}" "${REPRO_ROOT}/scripts/render_megatron_roles.py" \
  --actor-save "${SAVE_DIR}" \
  --critic-save "${CRITIC_SAVE_DIR}" \
  --actor-lr "${ACTOR_LR}" \
  --critic-lr "${CRITIC_LR}" \
  --output "${ROLE_CONFIG_PATH}"
if [[ -n "${LOAD_DIR}" ]]; then
  "${PYTHON_BIN}" "${REPRO_ROOT}/scripts/render_megatron_roles.py" \
    --actor-save "${SAVE_DIR}" \
    --critic-save "${CRITIC_SAVE_DIR}" \
    --actor-load "${LOAD_DIR}" \
    --critic-load "${CRITIC_LOAD_DIR}" \
    --actor-lr "${ACTOR_LR}" \
    --critic-lr "${CRITIC_LR}" \
    --output "${ROLE_CONFIG_PATH}"
elif [[ -n "${WARMSTART_DIR}" ]]; then
  "${PYTHON_BIN}" "${REPRO_ROOT}/scripts/render_megatron_roles.py" \
    --actor-save "${SAVE_DIR}" \
    --critic-save "${CRITIC_SAVE_DIR}" \
    --actor-load "${WARMSTART_DIR}" \
    --critic-load "${WARMSTART_DIR}" \
    --actor-lr "${ACTOR_LR}" \
    --critic-lr "${CRITIC_LR}" \
    --output "${ROLE_CONFIG_PATH}"
fi

PPO_ARGS=(
  --advantage-estimator ppo
  --custom-advantage-function-path compactionrl.adapters.slime.compactionrl_advantages
  --calculate-per-token-loss
  --gamma 1.0
  --kl-coef 0.0
  --kl-loss-coef "${KL_LOSS_COEF}"
  --kl-loss-type "${KL_LOSS_TYPE}"
  --entropy-coef 0.0
  --eps-clip 0.2
  --eps-clip-high 0.2
  --value-clip 0.2
  --num-critic-only-steps "${NUM_CRITIC_ONLY_STEPS}"
)
if [[ "${KL_LOSS_ENABLED}" == "1" ]]; then
  PPO_ARGS+=(--use-kl-loss)
fi

OPTIMIZER_ARGS=(
  --optimizer adam
  --lr "${ACTOR_LR}"
  --lr-decay-style constant
  --weight-decay 0.0
  --adam-beta1 0.9
  --adam-beta2 0.98
  --clip-grad 1.0
)

PARALLEL_ARGS=(
  --actor-num-nodes 1
  --actor-num-gpus-per-node "${ACTOR_GPUS}"
  --rollout-num-gpus "${ROLLOUT_GPUS}"
  --tensor-model-parallel-size "${TENSOR_PARALLEL_SIZE}"
  --pipeline-model-parallel-size 1
  --context-parallel-size 1
  --expert-model-parallel-size 1
  --expert-tensor-parallel-size 1
  --sequence-parallel
  --use-dynamic-batch-size
  --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"
)

SGLANG_ARGS=(
  --rollout-num-gpus-per-engine 1
  --sglang-mem-fraction-static 0.65
)
if [[ "${DETERMINISTIC_ROLLOUT}" == "1" ]]; then
  SGLANG_ARGS+=(--sglang-enable-deterministic-inference)
fi

MISC_ARGS=(
  --megatron-config-path "${ROLE_CONFIG_PATH}"
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --accumulate-allreduce-grads-in-fp32
  --attention-softmax-in-fp32
  --attention-backend flash
)
if [[ "${DETERMINISTIC_TRAINING}" == "1" ]]; then
  # Match the reproducibility recipe shipped by the pinned slime commit.
  # SGLang request determinism is separate and remains controlled by
  # DETERMINISTIC_ROLLOUT.
  MISC_ARGS+=(--deterministic-mode)
fi
if [[ -n "${LOAD_DIR}" ]]; then
  # Megatron restores per-param-group max_lr from the optimizer checkpoint.
  # Synchronize default groups with the role-specific override before the first
  # resumed update, while retaining the loaded Adam moments and sample count.
  MISC_ARGS+=(
    --custom-megatron-before-train-step-hook-path
    compactionrl.adapters.slime.sync_override_scheduler_param_groups
  )
fi

MASTER_ADDR_VALUE="${MASTER_ADDR:-127.0.0.1}"
export MASTER_ADDR="${MASTER_ADDR_VALUE}"
export PYTHONUNBUFFERED=1
"${RAY_BIN}" start --head --node-ip-address "${MASTER_ADDR_VALUE}" --num-gpus "${TOTAL_GPUS}" --disable-usage-stats

RUNTIME_ENV_JSON="$(
  REPRO_ROOT="${REPRO_ROOT}" SLIME_ROOT="${SLIME_ROOT}" MEGATRON_ROOT="${MEGATRON_ROOT}" \
  DETERMINISTIC_TRAINING="${DETERMINISTIC_TRAINING}" \
  "${PYTHON_BIN}" -c 'import json, os; root = os.environ["REPRO_ROOT"]; env = {"PYTHONPATH": ":".join([os.environ["MEGATRON_ROOT"], os.environ["SLIME_ROOT"], root, root + "/src"]), "CUDA_DEVICE_MAX_CONNECTIONS": "1", "NCCL_NVLS_ENABLE": os.environ.get("NCCL_NVLS_ENABLE", "0")}; env.update({"NCCL_ALGO": "Ring", "NVTE_ALLOW_NONDETERMINISTIC_ALGO": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}) if os.environ["DETERMINISTIC_TRAINING"] == "1" else None; print(json.dumps({"env_vars": env}))'
)"

"${RAY_BIN}" job submit --address="http://${MASTER_ADDR_VALUE}:8265" \
  --runtime-env-json="${RUNTIME_ENV_JSON}" \
  -- "${PYTHON_BIN}" "${SLIME_ROOT}/train.py" \
  "${MODEL_ARGS[@]}" \
  "${CKPT_ARGS[@]}" \
  "${ROLLOUT_ARGS[@]}" \
  "${PPO_ARGS[@]}" \
  "${OPTIMIZER_ARGS[@]}" \
  "${PARALLEL_ARGS[@]}" \
  "${SGLANG_ARGS[@]}" \
  "${MISC_ARGS[@]}"
