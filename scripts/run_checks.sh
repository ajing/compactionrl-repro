#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 scripts/summarize_sim_data.py data/synthetic >/dev/null
PYTHONPATH=src python3 scripts/summarize_sim_data.py data/synthetic_phase3 >/dev/null
PYTHONPATH=src python3 scripts/summarize_sim_data.py data/synthetic_phase5 >/dev/null
PYTHONPATH=src python3 scripts/summarize_sim_data.py data/synthetic_phase6 >/dev/null
python3 scripts/render_slime_args.py >/dev/null
PYTHONPATH=src python3 examples/toy_joint_training.py --seed 7 --episodes 12000
PYTHONPATH=src python3 experiments/long_horizon_memory_chain.py
if [[ -n "${SLIME_ROOT:-}" ]]; then
  python3 scripts/check_slime_compat.py --slime-root "${SLIME_ROOT}" >/dev/null
fi
