from __future__ import annotations

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class DeterministicLauncherTests(unittest.TestCase):
    def test_training_determinism_matches_pinned_slime_recipe(self) -> None:
        launcher = (
            ROOT / "integrations" / "slime" / "run_qwen25_05b_8gpu.sh"
        ).read_text(encoding="utf-8")
        for contract in (
            'DETERMINISTIC_TRAINING="${DETERMINISTIC_TRAINING:-0}"',
            "MISC_ARGS+=(--deterministic-mode)",
            '"NCCL_ALGO": "Ring"',
            '"NVTE_ALLOW_NONDETERMINISTIC_ALGO": "0"',
            '"CUBLAS_WORKSPACE_CONFIG": ":4096:8"',
        ):
            self.assertIn(contract, launcher)


if __name__ == "__main__":
    unittest.main()
