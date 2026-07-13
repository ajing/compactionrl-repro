from __future__ import annotations

import math
import unittest

from compactionrl.losses import PPOSegment, sequence_mean_ppo_loss, token_level_ppo_loss


class LossTests(unittest.TestCase):
    def test_token_level_normalization_differs_from_segment_mean(self) -> None:
        segments = (
            PPOSegment((0.0,), (0.0,), (1.0,)),
            PPOSegment((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (3.0, 3.0, 3.0)),
        )
        token_loss = token_level_ppo_loss(segments)
        segment_loss = sequence_mean_ppo_loss(segments)
        self.assertEqual(token_loss.token_count, 4)
        self.assertAlmostEqual(token_loss.loss, -2.5)
        self.assertAlmostEqual(segment_loss.loss, -2.0)

    def test_clipping_with_positive_and_negative_advantages(self) -> None:
        ratio = 1.5
        segment = PPOSegment(
            old_log_probs=(0.0, 0.0),
            new_log_probs=(math.log(ratio), math.log(ratio)),
            advantages=(1.0, -1.0),
        )
        result = token_level_ppo_loss((segment,), epsilon_low=0.2, epsilon_high=0.2)
        # Positive advantage clips at 1.2; negative advantage keeps the more
        # pessimistic 1.5 term. Mean loss = -mean(1.2, -1.5) = 0.15.
        self.assertAlmostEqual(result.loss, 0.15)
        self.assertEqual(result.clip_fraction, 1.0)

    def test_masked_tokens_do_not_contribute(self) -> None:
        segment = PPOSegment(
            old_log_probs=(0.0, 0.0),
            new_log_probs=(0.0, 0.0),
            advantages=(1.0, 100.0),
            loss_mask=(True, False),
        )
        result = token_level_ppo_loss((segment,))
        self.assertEqual(result.token_count, 1)
        self.assertEqual(result.loss, -1.0)


if __name__ == "__main__":
    unittest.main()
