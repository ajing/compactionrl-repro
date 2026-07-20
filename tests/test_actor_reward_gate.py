from __future__ import annotations

import unittest

from compactionrl.adapters.slime import actor_batch_has_positive_raw_reward


class Box:
    def __init__(self, inner):
        self.inner = inner


class ScalarTensor:
    def __init__(self, value: float):
        self.value = value

    def numel(self) -> int:
        return 1

    def item(self) -> float:
        return self.value


class ActorRewardGateTests(unittest.TestCase):
    @staticmethod
    def resolve(value):
        return value

    def test_positive_raw_reward_enables_actor(self) -> None:
        refs = [Box({"raw_reward": [ScalarTensor(-0.5), ScalarTensor(1.0)]})]
        self.assertTrue(
            actor_batch_has_positive_raw_reward(refs, object_getter=self.resolve)
        )

    def test_all_nonpositive_raw_rewards_skip_actor(self) -> None:
        refs = [Box({"raw_reward": [0.0, -1.0, 0.0]})]
        self.assertFalse(
            actor_batch_has_positive_raw_reward(refs, object_getter=self.resolve)
        )

    def test_gate_checks_all_rank_payloads(self) -> None:
        refs = [Box({"raw_reward": [0.0]}), Box({"raw_reward": [0.25]})]
        self.assertTrue(
            actor_batch_has_positive_raw_reward(refs, object_getter=self.resolve)
        )

    def test_configured_threshold_controls_actor_admission(self) -> None:
        refs = [Box({"raw_reward": [0.75, 0.95]})]
        self.assertTrue(
            actor_batch_has_positive_raw_reward(
                refs, object_getter=self.resolve, threshold=0.9
            )
        )
        self.assertFalse(
            actor_batch_has_positive_raw_reward(
                refs, object_getter=self.resolve, threshold=0.99
            )
        )

    def test_missing_raw_reward_is_rejected(self) -> None:
        with self.assertRaisesRegex(KeyError, "raw_reward"):
            actor_batch_has_positive_raw_reward(
                [Box({"rewards": [1.0]})], object_getter=self.resolve
            )

    def test_vector_reward_is_rejected(self) -> None:
        class VectorTensor(ScalarTensor):
            def numel(self) -> int:
                return 2

        with self.assertRaisesRegex(ValueError, "scalar rewards"):
            actor_batch_has_positive_raw_reward(
                [Box({"raw_reward": [VectorTensor(1.0)]})],
                object_getter=self.resolve,
            )


if __name__ == "__main__":
    unittest.main()
