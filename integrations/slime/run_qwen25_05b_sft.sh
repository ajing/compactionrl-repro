#!/usr/bin/env bash
# One-GPU action/terminal ordered-plan grammar warm-start on pinned THUDM/slime.
set -euo pipefail

REPRO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${SLIME_ROOT:?Set SLIME_ROOT to the pinned THUDM/slime checkout}"
: "${MEGATRON_ROOT:?Set MEGATRON_ROOT to the slime Megatron-LM checkout}"
: "${HF_CHECKPOINT:?Set HF_CHECKPOINT to Qwen2.5-0.5B-Instruct HF files}"
: "${TORCH_DIST_CHECKPOINT:?Set TORCH_DIST_CHECKPOINT to the converted torch_dist checkpoint}"
: "${SAVE_DIR:?Set SAVE_DIR to the grammar-SFT checkpoint directory}"

PROMPT_DATA_PATH="${PROMPT_DATA_PATH:-${REPRO_ROOT}/data/synthetic/plan_grammar_sft.jsonl}"
NUM_EPOCH="${NUM_EPOCH:-3}"
BATCH_SIZE="${BATCH_SIZE:-8}"
MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-2048}"
SFT_LR="${SFT_LR:-2e-6}"
SAVE_INTERVAL="${SAVE_INTERVAL:-10}"
SEED="${SEED:-23}"
DETERMINISTIC_TRAINING="${DETERMINISTIC_TRAINING:-1}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
RAY_BIN="${RAY_BIN:-ray}"

if [[ ! -f "${PROMPT_DATA_PATH}" ]]; then
  echo "grammar SFT dataset missing: ${PROMPT_DATA_PATH}" >&2
  exit 2
fi
if (( NUM_EPOCH <= 0 || BATCH_SIZE <= 0 || MAX_TOKENS_PER_GPU <= 0 )); then
  echo "NUM_EPOCH, BATCH_SIZE, and MAX_TOKENS_PER_GPU must be positive" >&2
  exit 2
fi
if [[ "${DETERMINISTIC_TRAINING}" != "0" && "${DETERMINISTIC_TRAINING}" != "1" ]]; then
  echo "DETERMINISTIC_TRAINING must be 0 or 1" >&2
  exit 2
fi

PINNED_COMMIT="$(tr -d '[:space:]' < "${REPRO_ROOT}/integrations/slime/UPSTREAM_PIN")"
ACTUAL_COMMIT="$(git -C "${SLIME_ROOT}" rev-parse HEAD)"
if [[ "${ACTUAL_COMMIT}" != "${PINNED_COMMIT}" ]]; then
  echo "slime commit mismatch: expected ${PINNED_COMMIT}, got ${ACTUAL_COMMIT}" >&2
  exit 2
fi

source "${SLIME_ROOT}/scripts/models/qwen2.5-0.5B.sh"
mkdir -p "${SAVE_DIR}"

SFT_ARGS=(
  --rollout-function-path slime.rollout.sft_rollout.generate_rollout
  --prompt-data "${PROMPT_DATA_PATH}"
  --input-key messages
  --metadata-key metadata
  --rollout-shuffle
  --num-epoch "${NUM_EPOCH}"
  --rollout-batch-size "${BATCH_SIZE}"
  --global-batch-size "${BATCH_SIZE}"
  --n-samples-per-prompt 1
  --rollout-max-context-len 4096
  --loss-type sft_loss
  --loss-mask-type qwen
  --calculate-per-token-loss
  --disable-compute-advantages-and-returns
  --debug-train-only
)

OPTIMIZER_ARGS=(
  --optimizer adam
  --lr "${SFT_LR}"
  --lr-decay-style constant
  --weight-decay 0.0
  --adam-beta1 0.9
  --adam-beta2 0.98
  --clip-grad 1.0
)

PARALLEL_ARGS=(
  --actor-num-nodes 1
  --actor-num-gpus-per-node 1
  --tensor-model-parallel-size 1
  --pipeline-model-parallel-size 1
  --context-parallel-size 1
  --expert-model-parallel-size 1
  --expert-tensor-parallel-size 1
  --sequence-parallel
  --use-dynamic-batch-size
  --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"
  --recompute-granularity full
  --recompute-method uniform
  --recompute-num-layers 1
)

MISC_ARGS=(
  --seed "${SEED}"
  --rollout-seed "${SEED}"
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --accumulate-allreduce-grads-in-fp32
  --attention-softmax-in-fp32
  --attention-backend flash
)
if [[ "${DETERMINISTIC_TRAINING}" == "1" ]]; then
  MISC_ARGS+=(--deterministic-mode)
fi

MASTER_ADDR_VALUE="${MASTER_ADDR:-127.0.0.1}"
export MASTER_ADDR="${MASTER_ADDR_VALUE}"
export PYTHONUNBUFFERED=1
"${RAY_BIN}" start --head --node-ip-address "${MASTER_ADDR_VALUE}" --num-gpus 1 --disable-usage-stats

RUNTIME_ENV_JSON="$(
  SLIME_ROOT="${SLIME_ROOT}" MEGATRON_ROOT="${MEGATRON_ROOT}" DETERMINISTIC_TRAINING="${DETERMINISTIC_TRAINING}" \
  "${PYTHON_BIN}" -c 'import json, os; env={"PYTHONPATH": ":".join([os.environ["MEGATRON_ROOT"], os.environ["SLIME_ROOT"]]), "CUDA_DEVICE_MAX_CONNECTIONS": "1", "NCCL_NVLS_ENABLE": "0", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}; env.update({"NCCL_ALGO": "Ring", "NVTE_ALLOW_NONDETERMINISTIC_ALGO": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}) if os.environ["DETERMINISTIC_TRAINING"] == "1" else None; print(json.dumps({"env_vars": env}))'
)"

"${RAY_BIN}" job submit --address="http://${MASTER_ADDR_VALUE}:8265" \
  --runtime-env-json="${RUNTIME_ENV_JSON}" \
  -- "${PYTHON_BIN}" "${SLIME_ROOT}/train_async.py" \
  "${MODEL_ARGS[@]}" \
  --hf-checkpoint "${HF_CHECKPOINT}" \
  --ref-load "${TORCH_DIST_CHECKPOINT}" \
  --save "${SAVE_DIR}" \
  --save-interval "${SAVE_INTERVAL}" \
  "${SFT_ARGS[@]}" \
  "${OPTIMIZER_ARGS[@]}" \
  "${PARALLEL_ARGS[@]}" \
  "${MISC_ARGS[@]}"
