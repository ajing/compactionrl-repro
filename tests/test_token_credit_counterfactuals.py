from __future__ import annotations

import unittest

from scripts.analyze_token_credit_counterfactuals import analyze_rollout_data


class TokenCreditCounterfactualTests(unittest.TestCase):
    def test_reconstructs_task_signal_and_occurrence_balance(self) -> None:
        payload = analyze_rollout_data(
            {
                "advantages": [[0.35, -0.15], [0.4]],
                "compactionrl_summary_token_credit_offsets": [
                    [0.25, -0.25],
                    [0.0],
                ],
                "loss_masks": [[1, 1], [1]],
                "sample_indices": [1001, 1002],
                "metadata": [
                    {
                        "compactionrl_summary_token_credit_records": [
                            {"kind": "supported"},
                            {"kind": "repeated"},
                        ]
                    },
                    {},
                ],
            }
        )
        self.assertAlmostEqual(payload["task_advantage"]["abs_sum"], 0.6)
        self.assertAlmostEqual(payload["auxiliary"]["abs_sum"], 0.5)
        self.assertAlmostEqual(payload["auxiliary"]["raw_abs_sum"], 2.0)
        self.assertEqual(payload["credited_tokens"], 2)
        self.assertEqual(
            payload["occurrence_records"]["counts"],
            {"supported": 1, "repeated": 1, "unsupported": 0},
        )
        self.assertEqual(payload["occurrence_mass_equivalents"]["supported"], 1.0)
        self.assertEqual(payload["occurrence_mass_equivalents"]["negative"], 1.0)
        self.assertEqual(
            payload["occurrence_balance"]["neutral_supported_weight"], 1.0
        )

    def test_rejects_execution_credit_and_bad_alignment(self) -> None:
        with self.assertRaisesRegex(ValueError, "execution"):
            analyze_rollout_data(
                {
                    "advantages": [[0.25]],
                    "compactionrl_summary_token_credit_offsets": [[0.25]],
                    "loss_masks": [[1]],
                    "sample_indices": [1000],
                    "metadata": [{}],
                }
            )
        with self.assertRaisesRegex(ValueError, "misalignment"):
            analyze_rollout_data(
                {
                    "advantages": [[0.25, 0.0]],
                    "compactionrl_summary_token_credit_offsets": [[0.25]],
                    "loss_masks": [[1, 1]],
                    "sample_indices": [1001],
                    "metadata": [{}],
                }
            )

    def test_rejects_nonpositive_current_coefficient(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive"):
            analyze_rollout_data(
                {
                    "advantages": [],
                    "compactionrl_summary_token_credit_offsets": [],
                    "loss_masks": [],
                    "sample_indices": [],
                    "metadata": [],
                },
                current_coefficient=0.0,
            )


if __name__ == "__main__":
    unittest.main()
