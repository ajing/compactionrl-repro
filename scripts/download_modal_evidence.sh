#!/usr/bin/env bash
# Download the lightweight, publication-relevant evidence for the latest run.
# Model/checkpoint tensors remain in Modal Volume and are represented by the
# remote audit's hashed inventory.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESULTS_DIR="${ROOT}/results/modal"
LATEST_PATH="${RESULTS_DIR}/latest_run.json"
mkdir -p "${RESULTS_DIR}"

uvx --from modal modal volume get compactionrl-results \
  /latest_run.json "${LATEST_PATH}" --force

RUN_ID="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["run_id"])' "${LATEST_PATH}")"
if [[ -z "${RUN_ID}" || "${RUN_ID}" == */* ]]; then
  echo "Invalid Modal run id: ${RUN_ID}" >&2
  exit 2
fi

RUN_DIR="${RESULTS_DIR}/runs/${RUN_ID}"
mkdir -p "${RUN_DIR}"
for name in run_manifest.json status.json e2e_audit.json e2e_audit.log train.log; do
  uvx --from modal modal volume get compactionrl-results \
    "/runs/${RUN_ID}/${name}" "${RUN_DIR}/${name}" --force
done

PYTHONPATH="${ROOT}:${ROOT}/src" python3 "${ROOT}/scripts/build_final_e2e_report.py"
