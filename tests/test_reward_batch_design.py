from __future__ import annotations

import unittest

from scripts.design_reward_bearing_batches import design, probability_at_least


class RewardBatchDesignTests(unittest.TestCase):
    def test_binomial_probability(self) -> None:
        self.assertAlmostEqual(probability_at_least(0.5, 3, 2), 0.5)

    def test_pools_only_frozen_actor_warmup(self) -> None:
        curves = [
            {
                "curve": [
                    {
                        "update": 0,
                        "logical_rollouts": 8,
                        "positive_logical_rollouts": 1,
                    },
                    {
                        "update": 1,
                        "logical_rollouts": 8,
                        "positive_logical_rollouts": 0,
                    },
                    {
                        "update": 2,
                        "logical_rollouts": 8,
                        "positive_logical_rollouts": 8,
                    },
                ]
            }
        ]
        report = design(
            curves,
            warmup_updates=2,
            candidate_batch_sizes=[8, 16],
            actor_batches=4,
            selected_batch_size=16,
            minimum_reward_bearing_actor_batches=2,
        )
        self.assertEqual(report["empirical_basis"]["positive_logical_rollouts"], 1)
        self.assertEqual(report["empirical_basis"]["logical_rollouts"], 16)
        self.assertEqual(report["protocol"]["selected_rollout_batch_size"], 16)


if __name__ == "__main__":
    unittest.main()
