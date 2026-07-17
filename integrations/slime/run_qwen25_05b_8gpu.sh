#!/usr/bin/env bash
# First live CompactionRL integration run on current THUDM/slime.
# Requires 8 visible NVIDIA GPUs: actor TP2 + critic TP2 + four rollout GPUs.
set -euo pipefail

REPRO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${SLIME_ROOT:?Set SLIME_ROOT to the pinned THUDM/slime checkout}"
: "${MEGATRON_ROOT:?Set MEGATRON_ROOT to slime's Megatron-LM checkout}"
: "${HF_CHECKPOINT:?Set HF_CHECKPOINT to Qwen2.5-0.5B-Instruct HF files}"
: "${TORCH_DIST_CHECKPOINT:?Set TORCH_DIST_CHECKPOINT to the converted torch_dist checkpoint}"

SAVE_DIR="${SAVE_DIR:-${REPRO_ROOT}/work/slime-checkpoints/qwen25-05b-compactionrl}"
NUM_ROLLOUT="${NUM_ROLLOUT:-1000}"
NUM_CRITIC_ONLY_STEPS="${NUM_CRITIC_ONLY_STEPS:-50}"
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-32}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-32}"
SAVE_DEBUG_ROLLOUTS="${SAVE_DEBUG_ROLLOUTS:-0}"

PINNED_COMMIT="$(tr -d '[:space:]' < "${REPRO_ROOT}/integrations/slime/UPSTREAM_PIN")"
ACTUAL_COMMIT="$(git -C "${SLIME_ROOT}" rev-parse HEAD)"
if [[ "${ACTUAL_COMMIT}" != "${PINNED_COMMIT}" ]]; then
  echo "slime commit mismatch: expected ${PINNED_COMMIT}, got ${ACTUAL_COMMIT}" >&2
  exit 2
fi

source "${SLIME_ROOT}/scripts/models/qwen2.5-0.5B.sh"

CKPT_ARGS=(
  --hf-checkpoint "${HF_CHECKPOINT}"
  --ref-load "${TORCH_DIST_CHECKPOINT}"
  --save "${SAVE_DIR}"
  --save-interval 100
)

ROLLOUT_ARGS=(
  --prompt-data "${REPRO_ROOT}/data/synthetic/train.jsonl"
  --input-key prompt
  --label-key label
  --metadata-key metadata
  --apply-chat-template
  --rollout-shuffle
  --custom-generate-function-path integrations.slime.rollout.generate
  --custom-config-path "${REPRO_ROOT}/integrations/slime/compactionrl.yaml"
  --num-rollout "${NUM_ROLLOUT}"
  --rollout-batch-size "${ROLLOUT_BATCH_SIZE}"
  --n-samples-per-prompt 1
  --rollout-max-context-len 512
  --rollout-max-response-len 512
  --rollout-temperature 1.0
  --rollout-top-p 1.0
  --global-batch-size "${GLOBAL_BATCH_SIZE}"
)
if [[ "${SAVE_DEBUG_ROLLOUTS}" == "1" ]]; then
  ROLLOUT_ARGS+=(--save-debug-rollout-data "${SAVE_DIR}/rollout_{rollout_id}.pt")
fi

PPO_ARGS=(
  --advantage-estimator ppo
  --custom-advantage-function-path compactionrl.adapters.slime:compactionrl_advantages
  --calculate-per-token-loss
  --gamma 1.0
  --kl-coef 0.0
  --kl-loss-coef 0.0
  --entropy-coef 0.0
  --eps-clip 0.2
  --eps-clip-high 0.2
  --value-clip 0.2
  --num-critic-only-steps "${NUM_CRITIC_ONLY_STEPS}"
)

OPTIMIZER_ARGS=(
  --optimizer adam
  --lr 2e-6
  --lr-decay-style constant
  --weight-decay 0.0
  --adam-beta1 0.9
  --adam-beta2 0.98
  --clip-grad 1.0
)

PARALLEL_ARGS=(
  --actor-num-nodes 1
  --actor-num-gpus-per-node 2
  --rollout-num-gpus 4
  --tensor-model-parallel-size 2
  --pipeline-model-parallel-size 1
  --context-parallel-size 1
  --expert-model-parallel-size 1
  --expert-tensor-parallel-size 1
  --sequence-parallel
  --use-dynamic-batch-size
  --max-tokens-per-gpu 4096
)

SGLANG_ARGS=(
  --rollout-num-gpus-per-engine 1
  --sglang-mem-fraction-static 0.65
)

MISC_ARGS=(
  --megatron-config-path "${REPRO_ROOT}/integrations/slime/megatron_roles.yaml"
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --accumulate-allreduce-grads-in-fp32
  --attention-softmax-in-fp32
  --attention-backend flash
)

export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export PYTHONUNBUFFERED=1
ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus 8 --disable-usage-stats

RUNTIME_ENV_JSON="$(
  REPRO_ROOT="${REPRO_ROOT}" SLIME_ROOT="${SLIME_ROOT}" MEGATRON_ROOT="${MEGATRON_ROOT}" \
  python3 -c 'import json, os; print(json.dumps({"env_vars": {"PYTHONPATH": ":".join([os.environ["MEGATRON_ROOT"], os.environ["SLIME_ROOT"], os.environ["REPRO_ROOT"]]), "CUDA_DEVICE_MAX_CONNECTIONS": "1"}}))'
)"

cd "${SLIME_ROOT}"
ray job submit --address="http://${MASTER_ADDR}:8265" \
  --runtime-env-json="${RUNTIME_ENV_JSON}" \
  -- python3 train.py \
  "${MODEL_ARGS[@]}" \
  "${CKPT_ARGS[@]}" \
  "${ROLLOUT_ARGS[@]}" \
  "${PPO_ARGS[@]}" \
  "${OPTIMIZER_ARGS[@]}" \
  "${PARALLEL_ARGS[@]}" \
  "${SGLANG_ARGS[@]}" \
  "${MISC_ARGS[@]}"
