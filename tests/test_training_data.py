import unittest

from compactionrl.training_data import (
    training_prompt_data_path,
    training_prompt_dataset,
)


class TrainingDataRoutingTest(unittest.TestCase):
    def test_phase10_through_phase17_share_the_frozen_phase10_dataset(self) -> None:
        for phase in range(10, 18):
            profile = f"ordered_plan_phase{phase}_candidate"
            self.assertEqual(
                training_prompt_dataset(profile),
                "synthetic_phase10",
            )
            self.assertEqual(
                training_prompt_data_path(profile),
                "/workspace/compactionrl-repro/data/synthetic_phase10/"
                "ordered_plan_train.jsonl",
            )

    def test_earlier_ordered_plan_phases_keep_their_namespaces(self) -> None:
        for phase in range(3, 10):
            self.assertEqual(
                training_prompt_dataset(
                    f"ordered_plan_phase{phase}_candidate"
                ),
                f"synthetic_phase{phase}",
            )
        self.assertEqual(
            training_prompt_data_path("ordered_plan_phase2"),
            "/workspace/compactionrl-repro/data/synthetic/"
            "ordered_plan_train.jsonl",
        )

    def test_non_ordered_profile_uses_the_curriculum(self) -> None:
        self.assertEqual(
            training_prompt_data_path("phase1"),
            "/workspace/compactionrl-repro/data/synthetic/"
            "curriculum_train.jsonl",
        )


if __name__ == "__main__":
    unittest.main()
