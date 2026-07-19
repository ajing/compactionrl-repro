from __future__ import annotations

import copy
import unittest

from scripts.audit_zero_reward_value_safety import audit


class ZeroRewardValueSafetyTests(unittest.TestCase):
    def setUp(self) -> None:
        zero = {
            "raw_reward": 0.0,
            "rewards": 0.0,
            "values": 0.0,
            "returns": 0.0,
            "advantages": 0.0,
            "compactionrl_boundary_value_gap_mean": 0.0,
            "compactionrl_boundary_value_gap_max": 0.0,
        }
        self.curve = {"total_positive_logical_rollouts": 0}
        self.diagnostics = {
            "arms": {
                "run": {
                    "actor_diagnostics": {"means": zero},
                    "actor_training": {
                        "first": {"loss": 0.0, "pg_loss": 0.0, "grad_norm": 0.0}
                    },
                    "critic": {
                        "first": {"value_loss": 0.0, "grad_norm": 0.0},
                        "last": {"value_loss": 0.0, "grad_norm": 0.0},
                    },
                    "actor_update_count": 1,
                    "critic_update_count": 2,
                }
            }
        }
        self.comparison = {
            "all_task_streams_match": True,
            "all_trajectories_match": True,
        }

    def test_neutral_zero_reward_batch_passes(self) -> None:
        report = audit(self.curve, self.diagnostics, self.comparison)
        self.assertTrue(report["passed"])
        self.assertEqual(report["failed_checks"], [])

    def test_spurious_value_update_fails(self) -> None:
        diagnostics = copy.deepcopy(self.diagnostics)
        diagnostics["arms"]["run"]["actor_diagnostics"]["means"]["values"] = 0.25
        diagnostics["arms"]["run"]["actor_training"]["first"]["grad_norm"] = 3.0
        report = audit(self.curve, diagnostics, self.comparison)
        self.assertFalse(report["passed"])
        self.assertIn("zero_value", report["failed_checks"])
        self.assertIn("zero_actor_grad_norm", report["failed_checks"])


if __name__ == "__main__":
    unittest.main()
