from __future__ import annotations

import unittest

from compactionrl.rewards import (
    aggregate_summary_fidelity,
    classify_plan_token_occurrences,
    observed_ordered_plan_milestones,
    plan_summary_fidelity,
    shape_dense_failure_fidelity_reward,
    shape_terminal_reward,
)


class RewardTests(unittest.TestCase):
    def test_observed_milestones_exclude_future_records(self) -> None:
        self.assertEqual(
            observed_ordered_plan_milestones(
                "prepare-11111>migrate-22222>verify-33333",
                [1, 5, 10],
                6,
            ),
            ("prepare-11111", "migrate-22222"),
        )

    def test_fidelity_rewards_exact_observed_plan(self) -> None:
        result = plan_summary_fidelity(
            "Ordered plan: prepare-11111 then migrate-22222.",
            ("prepare-11111", "migrate-22222"),
        )
        self.assertEqual(result.precision, 1.0)
        self.assertEqual(result.recall, 1.0)
        self.assertEqual(result.f1, 1.0)
        self.assertEqual(result.invented_tokens, ())
        self.assertEqual(result.repeated_tokens, ())

    def test_fidelity_penalizes_invention_repetition_and_omission(self) -> None:
        result = plan_summary_fidelity(
            "prepare-11111 prepare-11111 verify-99999",
            ("prepare-11111", "migrate-22222"),
        )
        self.assertAlmostEqual(result.precision, 1 / 3)
        self.assertAlmostEqual(result.recall, 1 / 2)
        self.assertAlmostEqual(result.f1, 0.4)
        self.assertEqual(result.invented_tokens, ("verify-99999",))
        self.assertEqual(result.repeated_tokens, ("prepare-11111",))

    def test_future_milestone_counts_as_invention(self) -> None:
        result = plan_summary_fidelity(
            "prepare-11111 migrate-22222",
            ("prepare-11111",),
        )
        self.assertEqual(result.invented_tokens, ("migrate-22222",))
        self.assertAlmostEqual(result.f1, 2 / 3)

    def test_plan_token_occurrences_have_local_credit_classes(self) -> None:
        summary = (
            "prepare-11111 then migrate-22222; prepare-11111 and verify-99999"
        )
        occurrences = classify_plan_token_occurrences(
            summary,
            ("prepare-11111", "migrate-22222"),
        )
        self.assertEqual(
            [(row.token, row.kind) for row in occurrences],
            [
                ("prepare-11111", "supported"),
                ("migrate-22222", "supported"),
                ("prepare-11111", "repeated"),
                ("verify-99999", "unsupported"),
            ],
        )
        self.assertEqual(
            [summary[row.start : row.end] for row in occurrences],
            [row.token for row in occurrences],
        )

    def test_minimum_aggregation_and_shared_reward(self) -> None:
        self.assertEqual(
            aggregate_summary_fidelity([1.0, 0.75], aggregation="minimum"),
            0.75,
        )
        self.assertEqual(aggregate_summary_fidelity([]), 1.0)
        self.assertEqual(shape_terminal_reward(1.0, 0.75), 0.75)
        self.assertEqual(shape_terminal_reward(0.0, 1.0), 0.0)

    def test_dense_failure_reward_preserves_success_and_orders_failures(self) -> None:
        self.assertEqual(shape_dense_failure_fidelity_reward(1.0, 0.75), 0.75)
        self.assertEqual(shape_dense_failure_fidelity_reward(0.0, 1.0), 0.0)
        self.assertEqual(shape_dense_failure_fidelity_reward(0.0, 0.75), -0.25)
        self.assertEqual(shape_dense_failure_fidelity_reward(0.0, 0.0), -1.0)
        with self.assertRaisesRegex(ValueError, "binary task reward"):
            shape_dense_failure_fidelity_reward(0.5, 0.75)


if __name__ == "__main__":
    unittest.main()
