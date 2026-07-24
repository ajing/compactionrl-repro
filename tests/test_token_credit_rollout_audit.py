import unittest

from scripts.audit_token_credit_rollout import audit_payload


class TokenCreditRolloutAuditTest(unittest.TestCase):
    def test_audits_occurrence_mass_and_execution_isolation(self) -> None:
        payload = {
            "samples": [
                {
                    "index": 0,
                    "response_length": 2,
                    "metadata": {"compactionrl_segment_kind": "execution"},
                    "train_metadata": {},
                },
                {
                    "index": 1,
                    "response_length": 5,
                    "metadata": {
                        "compactionrl_segment_kind": "summary",
                        "compactionrl_summary_token_credit_records": [
                            {
                                "kind": "supported",
                                "token_positions": [0, 1],
                                "total_raw_credit": 1.0,
                            },
                            {
                                "kind": "repeated",
                                "token_positions": [2],
                                "total_raw_credit": -1.0,
                            },
                            {
                                "kind": "unsupported",
                                "token_positions": [3, 4],
                                "total_raw_credit": -1.0,
                            },
                        ],
                    },
                    "train_metadata": {
                        "compactionrl_summary_token_credit": [
                            0.5,
                            0.5,
                            -1.0,
                            -0.5,
                            -0.5,
                        ]
                    },
                },
            ]
        }
        report = audit_payload(payload)
        self.assertTrue(report["passed"], report["errors"])
        self.assertEqual(report["occurrence_counts"]["supported"], 1)
        self.assertEqual(report["positive_credit_tokens"], 2)
        self.assertEqual(report["negative_credit_tokens"], 3)

    def test_rejects_credit_outside_occurrence(self) -> None:
        payload = {
            "samples": [
                {
                    "index": 0,
                    "response_length": 1,
                    "metadata": {"compactionrl_segment_kind": "execution"},
                    "train_metadata": {},
                },
                {
                    "index": 1,
                    "response_length": 2,
                    "metadata": {
                        "compactionrl_segment_kind": "summary",
                        "compactionrl_summary_token_credit_records": [],
                    },
                    "train_metadata": {
                        "compactionrl_summary_token_credit": [1.0, 0.0]
                    },
                },
            ]
        }
        report = audit_payload(payload)
        self.assertFalse(report["passed"])
        self.assertTrue(
            any("outside plan occurrences" in error for error in report["errors"])
        )


if __name__ == "__main__":
    unittest.main()
