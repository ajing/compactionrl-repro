from __future__ import annotations

import unittest

from scripts.analyze_actor_advantages import summarize_rollout_data


class ActorAdvantageAnalysisTests(unittest.TestCase):
    def test_partitions_policy_advantage_mass_by_raw_reward(self) -> None:
        payload = summarize_rollout_data(
            {
                "rollout_ids": [1, 1, 2],
                "rewards": [1.0, 1.0, 0.0],
                "loss_masks": [[1, 0], [1], [1, 1]],
                "advantages": [[0.4, 9.0], [-0.1], [0.2, -0.3]],
            }
        )
        self.assertEqual(payload["logical_rollouts"], 2)
        self.assertEqual(payload["classes"]["positive_reward"]["policy_tokens"], 2)
        self.assertAlmostEqual(
            payload["classes"]["positive_reward"]["advantage_abs_sum"], 0.5
        )
        self.assertAlmostEqual(
            payload["classes"]["zero_reward"]["advantage_abs_sum"], 0.5
        )
        self.assertAlmostEqual(payload["zero_reward_absolute_advantage_share"], 0.5)

    def test_rejects_inconsistent_logical_rewards(self) -> None:
        with self.assertRaisesRegex(ValueError, "logical reward contract"):
            summarize_rollout_data(
                {
                    "rollout_ids": [1, 1],
                    "rewards": [0.0, 1.0],
                    "loss_masks": [[1], [1]],
                    "advantages": [[0.1], [0.1]],
                }
            )


if __name__ == "__main__":
    unittest.main()
