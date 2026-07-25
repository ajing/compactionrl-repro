import unittest

from scripts.analyze_causal_prefix_counterfactual import analyze


class CausalPrefixCounterfactualTest(unittest.TestCase):
    def test_joins_exact_tokens_and_conserves_scaled_mass(self) -> None:
        train = {
            "sample_indices": [1001],
            "advantages": [[0.2, 0.3, -0.0625, -0.0625]],
            "compactionrl_summary_token_credit_offsets": [
                [0.0, 0.0, -0.0625, -0.0625]
            ],
            "loss_masks": [[1, 1, 1, 1]],
        }
        audit = {
            "phase17_counterfactual": {
                "rows": [
                    {
                        "structural_prefix": True,
                        "sample_index": 1001,
                        "kind": "repeated",
                        "causal_prefix_token_positions": [0, 1],
                        "occurrence_token_positions": [2, 3],
                    }
                ]
            }
        }
        report = analyze(train, audit)
        self.assertTrue(report["passed"])
        self.assertAlmostEqual(report["prefix_task_advantage_abs_sum"], 0.5)
        self.assertAlmostEqual(report["prefix_new_auxiliary_abs_sum"], 0.09375)
        self.assertAlmostEqual(report["occurrence_old_auxiliary_abs_sum"], 0.125)
        self.assertAlmostEqual(report["occurrence_new_auxiliary_abs_sum"], 0.03125)
        self.assertAlmostEqual(report["mass_relocation_error"], 0.0)

    def test_accepts_live_train_dump_wrapper(self) -> None:
        train = {
            "rollout_data": {
                "sample_indices": [1001],
                "advantages": [[0.0, -0.125]],
                "compactionrl_summary_token_credit_offsets": [[0.0, -0.125]],
                "loss_masks": [[1, 1]],
            }
        }
        audit = {
            "phase17_counterfactual": {
                "rows": [
                    {
                        "structural_prefix": True,
                        "sample_index": 1001,
                        "kind": "repeated",
                        "causal_prefix_token_positions": [0],
                        "occurrence_token_positions": [1],
                    }
                ]
            }
        }
        report = analyze(train, audit)
        self.assertTrue(report["passed"])
        self.assertEqual(report["train_payload_schema_path"], "rollout_data")


if __name__ == "__main__":
    unittest.main()
