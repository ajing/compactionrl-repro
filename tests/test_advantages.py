from __future__ import annotations

import math
import unittest

from compactionrl.advantages import (
    SegmentSignals,
    cross_trajectory_gae,
    full_terminal_gae_reference,
    length_adaptive_lambda,
    local_gae,
    terminal_reward_vector,
)


class AdvantageTests(unittest.TestCase):
    def test_local_gae(self) -> None:
        advantages, returns = local_gae(
            rewards=(0.0, 0.0, 1.0),
            values=(0.0, 0.0, 0.0),
            gamma=1.0,
            gae_lambda=0.5,
        )
        self.assertEqual(advantages, (0.25, 0.5, 1.0))
        self.assertEqual(returns, advantages)

    def test_cross_trajectory_distance_matches_zero_critic_reference(self) -> None:
        segments = (
            SegmentSignals(terminal_reward_vector(2, 1.0), (0.0, 0.0), "execution"),
            SegmentSignals(terminal_reward_vector(1, 1.0), (0.0,), "summary"),
        )
        estimates = cross_trajectory_gae(segments, gamma=1.0, lambdas=0.5)
        reference = full_terminal_gae_reference((2, 1), 1.0, gamma=1.0, gae_lambda=0.5)
        self.assertEqual(tuple(item.advantages for item in estimates), reference)
        self.assertEqual(estimates[0].later_optimized_tokens, 1)
        self.assertEqual(estimates[0].correction, 0.5)
        self.assertEqual(estimates[1].correction, 1.0)

    def test_summary_and_execution_segments_share_reward(self) -> None:
        estimates = cross_trajectory_gae(
            (
                SegmentSignals(terminal_reward_vector(1, 2.0), (0.0,), "summary"),
                SegmentSignals(terminal_reward_vector(1, 2.0), (0.0,), "execution"),
            ),
            gamma=1.0,
            lambdas=0.9,
        )
        self.assertAlmostEqual(estimates[0].advantages[0], 1.8)
        self.assertAlmostEqual(estimates[1].advantages[0], 2.0)

    def test_length_adaptive_lambda(self) -> None:
        self.assertAlmostEqual(length_adaptive_lambda(10, alpha=1.5), 1.0 - 1.0 / 15.0)
        # One response-length worth of discount is close to exp(-1/alpha).
        value = length_adaptive_lambda(10_000, alpha=1.5) ** 10_000
        self.assertAlmostEqual(value, math.exp(-1.0 / 1.5), delta=1e-4)

    def test_invalid_segment(self) -> None:
        with self.assertRaises(ValueError):
            SegmentSignals((), ())
        with self.assertRaises(ValueError):
            terminal_reward_vector(0, 1.0)


if __name__ == "__main__":
    unittest.main()
