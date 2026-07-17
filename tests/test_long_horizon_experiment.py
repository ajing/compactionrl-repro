from __future__ import annotations

import json
from pathlib import Path
import unittest

from experiments.long_horizon_memory_chain import (
    ExperimentConfig,
    make_trace,
    run_training,
)


ROOT = Path(__file__).resolve().parents[1]


class LongHorizonExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        raw = json.loads(
            (ROOT / "configs" / "long_horizon_experiment.json").read_text(
                encoding="utf-8"
            )
        )
        cls.config = ExperimentConfig.from_mapping(raw)

    def test_joint_training_crosses_long_horizon_gate(self) -> None:
        joint, _, _ = run_training(self.config, seed=7, train_summary=True)
        frozen, _, _ = run_training(self.config, seed=7, train_summary=False)
        self.assertGreater(joint["final_expected_accuracy"], 0.95)
        self.assertGreater(
            joint["final_expected_accuracy"] - frozen["final_expected_accuracy"],
            0.30,
        )

    def test_trace_crosses_three_context_resets(self) -> None:
        _, summary_policy, execution_policy = run_training(
            self.config, seed=7, train_summary=True
        )
        trace = make_trace(self.config, summary_policy, execution_policy, hidden=1)
        self.assertEqual(len(trace["compactions"]), 3)
        self.assertEqual(trace["terminal_reward"], 1)
        self.assertTrue(trace["initial_fact_outside_final_recent_tail"])

    def test_earlier_summary_has_stronger_distance_discount(self) -> None:
        result, _, _ = run_training(self.config, seed=7, train_summary=True)
        corrections = result["summary_cross_trajectory_corrections"]
        self.assertEqual(len(corrections), 3)
        self.assertLess(corrections[0], corrections[1])
        self.assertLess(corrections[1], corrections[2])


if __name__ == "__main__":
    unittest.main()
