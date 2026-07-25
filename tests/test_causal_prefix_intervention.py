import unittest

from scripts.audit_causal_prefix_intervention import audit


def train(advantages, offsets):
    return {
        "rollout_data": {
            "sample_indices": [1],
            "raw_reward": [[1.0, 1.0]],
            "rewards": [[1.0, 1.0]],
            "values": [[0.2, 0.3]],
            "returns": [[0.4, 0.5]],
            "loss_masks": [[1.0, 1.0]],
            "advantages": [advantages],
            "compactionrl_summary_token_credit_offsets": [offsets],
        }
    }


def rollout(raw, prefix):
    return {
        "samples": [
            {
                "index": 1,
                "train_metadata": {
                    "compactionrl_summary_token_credit": raw,
                },
                "metadata": {
                    "compactionrl_summary_token_credit_records": [
                        {
                            "causal_prefix_token_positions": prefix,
                            "negative_event_prefix_fraction": 0.75 if prefix else 0.0,
                        }
                    ]
                },
            }
        ]
    }


class CausalPrefixInterventionAuditTest(unittest.TestCase):
    def test_accepts_an_actor_only_mass_redistribution(self) -> None:
        report = audit(
            train([0.875, 0.875], [0.0, -0.125]),
            train([0.78125, 0.96875], [-0.09375, -0.03125]),
            rollout([0.0, -1.0], []),
            rollout([-0.75, -0.25], [0]),
        )
        self.assertTrue(report["passed"], report)
        self.assertEqual(report["changed_offset_tokens"], 2)
        self.assertAlmostEqual(report["offset_delta_l1"], 0.1875)
        self.assertAlmostEqual(report["offset_delta_sum"], 0.0)

    def test_rejects_a_changed_task_advantage(self) -> None:
        report = audit(
            train([0.875, 0.875], [0.0, -0.125]),
            train([0.8, 0.96875], [-0.09375, -0.03125]),
            rollout([0.0, -1.0], []),
            rollout([-0.75, -0.25], [0]),
        )
        self.assertFalse(report["passed"])
        self.assertGreater(report["task_advantage_max_error"], 0.0)


if __name__ == "__main__":
    unittest.main()
