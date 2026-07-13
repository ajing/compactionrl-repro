from __future__ import annotations

import unittest

from examples import toy_joint_training


class ToyTrainingTests(unittest.TestCase):
    def test_joint_training_beats_frozen_summary(self) -> None:
        joint = toy_joint_training.run_experiment(seed=7, episodes=12_000, train_summary=True)
        frozen = toy_joint_training.run_experiment(seed=7, episodes=12_000, train_summary=False)
        self.assertGreater(joint["final_expected_accuracy"], 0.85)
        self.assertGreater(
            joint["final_expected_accuracy"],
            frozen["final_expected_accuracy"] + 0.20,
        )


if __name__ == "__main__":
    unittest.main()
