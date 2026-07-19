#!/usr/bin/env bash
set -euo pipefail

REPRO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${SLIME_ROOT:?Set SLIME_ROOT to the pinned THUDM/slime checkout}"
: "${MEGATRON_ROOT:?Set MEGATRON_ROOT to the slime Megatron-LM checkout}"
: "${HF_CHECKPOINT:?Set HF_CHECKPOINT to Qwen2.5-0.5B-Instruct HF files}"
: "${LOAD_CHECKPOINT:?Set LOAD_CHECKPOINT to a Megatron checkpoint directory}"
: "${EVAL_DATA_PATH:?Set EVAL_DATA_PATH to the fixed held-out JSONL}"
: "${EVAL_DIR:?Set EVAL_DIR to the evaluation artifact directory}"

PROMPT_DATA_PATH="${PROMPT_DATA_PATH:-${REPRO_ROOT}/data/synthetic/curriculum_train.jsonl}"
COMPACTIONRL_CONFIG_PATH="${COMPACTIONRL_CONFIG_PATH:-${REPRO_ROOT}/integrations/slime/compactionrl.yaml}"
TOTAL_GPUS="${TOTAL_GPUS:-2}"
ROLLOUT_GPUS="${ROLLOUT_GPUS:-1}"
SEED="${SEED:-17}"
ROLLOUT_SEED="${ROLLOUT_SEED:-42}"
DETERMINISTIC_ROLLOUT="${DETERMINISTIC_ROLLOUT:-0}"
EVAL_MAX_CONTEXT_LEN="${EVAL_MAX_CONTEXT_LEN:-1024}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
RAY_BIN="${RAY_BIN:-ray}"

if (( TOTAL_GPUS != 1 + ROLLOUT_GPUS )); then
  echo "Eval GPU split must satisfy actor(1) + rollout = total" >&2
  exit 2
fi
if [[ "${DETERMINISTIC_ROLLOUT}" != "0" && "${DETERMINISTIC_ROLLOUT}" != "1" ]]; then
  echo "DETERMINISTIC_ROLLOUT must be 0 or 1" >&2
  exit 2
fi
if (( ROLLOUT_SEED < 0 )); then
  echo "ROLLOUT_SEED must be non-negative" >&2
  exit 2
fi
if (( EVAL_MAX_CONTEXT_LEN < 1024 )); then
  echo "EVAL_MAX_CONTEXT_LEN must be at least 1024" >&2
  exit 2
fi

PINNED_COMMIT="$(tr -d '[:space:]' < "${REPRO_ROOT}/integrations/slime/UPSTREAM_PIN")"
ACTUAL_COMMIT="$(git -C "${SLIME_ROOT}" rev-parse HEAD)"
if [[ "${ACTUAL_COMMIT}" != "${PINNED_COMMIT}" ]]; then
  echo "slime commit mismatch: expected ${PINNED_COMMIT}, got ${ACTUAL_COMMIT}" >&2
  exit 2
fi
if [[ ! -f "${LOAD_CHECKPOINT}/latest_checkpointed_iteration.txt" ]]; then
  echo "LOAD_CHECKPOINT has no latest_checkpointed_iteration.txt: ${LOAD_CHECKPOINT}" >&2
  exit 2
fi

SGLANG_DETERMINISM_ARGS=()
if [[ "${DETERMINISTIC_ROLLOUT}" == "1" ]]; then
  SGLANG_DETERMINISM_ARGS+=(--sglang-enable-deterministic-inference)
fi

mkdir -p "${EVAL_DIR}"
source "${SLIME_ROOT}/scripts/models/qwen2.5-0.5B.sh"

MASTER_ADDR_VALUE="${MASTER_ADDR:-127.0.0.1}"
export MASTER_ADDR="${MASTER_ADDR_VALUE}"
export PYTHONUNBUFFERED=1
"${RAY_BIN}" start --head --node-ip-address "${MASTER_ADDR_VALUE}" --num-gpus "${TOTAL_GPUS}" --disable-usage-stats

RUNTIME_ENV_JSON="$(
  REPRO_ROOT="${REPRO_ROOT}" SLIME_ROOT="${SLIME_ROOT}" MEGATRON_ROOT="${MEGATRON_ROOT}" \
  "${PYTHON_BIN}" -c 'import json, os; root = os.environ["REPRO_ROOT"]; print(json.dumps({"env_vars": {"PYTHONPATH": ":".join([os.environ["MEGATRON_ROOT"], os.environ["SLIME_ROOT"], root, root + "/src"]), "CUDA_DEVICE_MAX_CONNECTIONS": "1", "NCCL_NVLS_ENABLE": os.environ.get("NCCL_NVLS_ENABLE", "0")}}))'
)"

"${RAY_BIN}" job submit --address="http://${MASTER_ADDR_VALUE}:8265" \
  --runtime-env-json="${RUNTIME_ENV_JSON}" \
  -- "${PYTHON_BIN}" "${SLIME_ROOT}/train.py" \
  "${MODEL_ARGS[@]}" \
  --hf-checkpoint "${HF_CHECKPOINT}" \
  --load "${LOAD_CHECKPOINT}" \
  --no-load-optim \
  --no-load-rng \
  --prompt-data "${PROMPT_DATA_PATH}" \
  --input-key prompt \
  --label-key label \
  --metadata-key metadata \
  --apply-chat-template \
  --custom-generate-function-path integrations.slime.rollout.generate \
  --custom-config-path "${COMPACTIONRL_CONFIG_PATH}" \
  --num-rollout 0 \
  --rollout-batch-size 8 \
  --n-samples-per-prompt 1 \
  --rollout-max-context-len "${EVAL_MAX_CONTEXT_LEN}" \
  --rollout-max-response-len "${EVAL_MAX_CONTEXT_LEN}" \
  --rollout-temperature 1.0 \
  --rollout-top-p 1.0 \
  --global-batch-size 8 \
  --seed "${SEED}" \
  --rollout-seed "${ROLLOUT_SEED}" \
  --eval-interval 1 \
  --eval-prompt-data heldout "${EVAL_DATA_PATH}" \
  --eval-input-key prompt \
  --eval-label-key label \
  --n-samples-per-eval-prompt 1 \
  --eval-temperature 0.0 \
  --eval-top-p 1.0 \
  --eval-max-prompt-len "${EVAL_MAX_CONTEXT_LEN}" \
  --eval-max-response-len "${EVAL_MAX_CONTEXT_LEN}" \
  --save-debug-rollout-data "${EVAL_DIR}/rollout_{rollout_id}.pt" \
  --advantage-estimator ppo \
  --calculate-per-token-loss \
  --gamma 1.0 \
  --kl-coef 0.0 \
  --kl-loss-coef 0.0 \
  --entropy-coef 0.0 \
  --optimizer adam \
  --lr 2e-6 \
  --lr-decay-iters 1 \
  --lr-decay-style constant \
  --weight-decay 0.0 \
  --adam-beta1 0.9 \
  --adam-beta2 0.98 \
  --clip-grad 1.0 \
  --actor-num-nodes 1 \
  --actor-num-gpus-per-node 1 \
  --rollout-num-gpus "${ROLLOUT_GPUS}" \
  --rollout-num-gpus-per-engine 1 \
  --tensor-model-parallel-size 1 \
  --pipeline-model-parallel-size 1 \
  --context-parallel-size 1 \
  --expert-model-parallel-size 1 \
  --expert-tensor-parallel-size 1 \
  --sequence-parallel \
  --use-dynamic-batch-size \
  --max-tokens-per-gpu "${EVAL_MAX_CONTEXT_LEN}" \
  --sglang-mem-fraction-static 0.65 \
  "${SGLANG_DETERMINISM_ARGS[@]}" \
  --megatron-config-path "${REPRO_ROOT}/integrations/slime/megatron_roles.yaml" \
  --attention-dropout 0.0 \
  --hidden-dropout 0.0 \
  --accumulate-allreduce-grads-in-fp32 \
  --attention-softmax-in-fp32 \
  --attention-backend flash
