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
                    "response_length": 7,
                    "metadata": {
                        "compactionrl_segment_kind": "summary",
                        "compactionrl_summary_fidelity": {
                            "expected_tokens": ["prepare-1"]
                        },
                        "compactionrl_summary_token_credit_records": [
                            {
                                "kind": "supported",
                                "token": "prepare-1",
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
                            0.0,
                            0.0,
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
        self.assertEqual(
            report["phase16_counterfactual"][
                "bounded_tail_tokens_at_25_per_summary"
            ],
            2,
        )
        phase17 = report["phase17_counterfactual"]
        self.assertEqual(phase17["negative_events"], 2)
        self.assertEqual(phase17["prefix_eligible_events"], 0)
        self.assertEqual(phase17["total_negative_event_raw_mass"], -2.0)

    def test_phase17_counterfactual_moves_mass_to_exact_gap_tokens(self) -> None:
        class StructuralTokenizer:
            def decode(self, token_ids, **_kwargs):
                return "ORDERED PLAN:"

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
                    "response_length": 8,
                    "tokens": [100, 101, 102, 103, 104, 105, 106, 107],
                    "metadata": {
                        "compactionrl_segment_kind": "summary",
                        "compactionrl_summary_token_credit_records": [
                            {
                                "kind": "supported",
                                "token": "prepare-1",
                                "token_positions": [0, 1],
                                "total_raw_credit": 1.0,
                            },
                            {
                                "kind": "repeated",
                                "token": "prepare-1",
                                "token_positions": [6, 7],
                                "total_raw_credit": -1.0,
                            },
                        ],
                    },
                    "train_metadata": {
                        "compactionrl_summary_token_credit": [
                            0.5,
                            0.5,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            -0.5,
                            -0.5,
                        ]
                    },
                },
            ]
        }
        report = audit_payload(payload, tokenizer=StructuralTokenizer())
        phase17 = report["phase17_counterfactual"]
        self.assertEqual(phase17["prefix_eligible_events"], 1)
        self.assertEqual(phase17["causal_prefix_tokens"], 4)
        row = phase17["rows"][0]
        self.assertEqual(row["candidate_prefix_token_positions"], [2, 3, 4, 5])
        self.assertEqual(row["candidate_prefix_token_ids"], [102, 103, 104, 105])
        self.assertEqual(row["causal_prefix_token_positions"], [2, 3, 4, 5])
        self.assertEqual(row["prefix_raw_mass"], -0.75)
        self.assertEqual(row["occurrence_raw_mass"], -0.25)
        self.assertEqual(row["event_raw_mass"], -1.0)

    def test_phase17_live_schema_audits_recorded_prefix_without_reselection(self) -> None:
        class StructuralTokenizer:
            def decode(self, token_ids, **_kwargs):
                return "ORDERED PLAN:" if token_ids else ""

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
                    "response_length": 9,
                    "tokens": [100, 101, 102, 103, 104, 105, 106, 107, 108],
                    "metadata": {
                        "compactionrl_segment_kind": "summary",
                        "compactionrl_summary_token_credit_records": [
                            {
                                "kind": "supported",
                                "token": "prepare-1",
                                "token_positions": [0, 1],
                                "occurrence_token_positions": [0, 1],
                                "causal_prefix_token_positions": [],
                                "negative_event_prefix_fraction": 0.0,
                                "causal_prefix_structural_marker": None,
                                "total_raw_credit": 1.0,
                            },
                            {
                                "kind": "repeated",
                                "token": "prepare-1",
                                "token_positions": [2, 3, 4, 5, 6, 7],
                                "occurrence_token_positions": [6, 7],
                                "causal_prefix_token_positions": [2, 3, 4, 5],
                                "negative_event_prefix_fraction": 0.75,
                                "causal_prefix_structural_marker": "ORDERED PLAN:",
                                "total_raw_credit": -1.0,
                            },
                            {
                                "kind": "unsupported",
                                "token": "prepare-2",
                                "token_positions": [8],
                                "occurrence_token_positions": [8],
                                "causal_prefix_token_positions": [],
                                "negative_event_prefix_fraction": 0.0,
                                "causal_prefix_structural_marker": None,
                                "total_raw_credit": -1.0,
                            },
                        ],
                    },
                    "train_metadata": {
                        "compactionrl_summary_token_credit": [
                            0.5,
                            0.5,
                            -0.1875,
                            -0.1875,
                            -0.1875,
                            -0.1875,
                            -0.125,
                            -0.125,
                            -1.0,
                        ]
                    },
                },
            ]
        }
        report = audit_payload(payload, tokenizer=StructuralTokenizer())
        self.assertTrue(report["passed"], report["errors"])
        phase17 = report["phase17_counterfactual"]
        self.assertEqual(phase17["analysis_mode"], "live_recorded_support")
        self.assertEqual(phase17["prefix_eligible_events"], 1)
        self.assertEqual(phase17["causal_prefix_tokens"], 4)
        self.assertEqual(phase17["prefix_raw_mass"], -0.75)
        self.assertEqual(
            phase17["occurrence_raw_mass_after_redistribution"],
            -1.25,
        )
        self.assertEqual(
            phase17["rows"][0]["occurrence_token_positions"],
            [6, 7],
        )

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

    def test_accepts_bounded_post_coverage_tail_record(self) -> None:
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
                    "response_length": 5,
                    "metadata": {
                        "compactionrl_segment_kind": "summary",
                        "compactionrl_summary_token_credit_records": [
                            {
                                "kind": "supported",
                                "token_positions": [0],
                                "total_raw_credit": 1.0,
                            },
                            {
                                "kind": "repeated",
                                "token_positions": [1],
                                "total_raw_credit": -1.0,
                            },
                            {
                                "kind": "unsupported",
                                "token_positions": [2],
                                "total_raw_credit": -1.0,
                            },
                            {
                                "kind": "post_coverage_tail",
                                "token_positions": [3, 4],
                                "total_raw_credit": -0.04,
                            },
                        ],
                    },
                    "train_metadata": {
                        "compactionrl_summary_token_credit": [
                            1.0,
                            -1.0,
                            -1.0,
                            -0.02,
                            -0.02,
                        ]
                    },
                },
            ]
        }
        report = audit_payload(payload)
        self.assertTrue(report["passed"], report["errors"])
        self.assertEqual(
            report["occurrence_counts"]["post_coverage_tail"],
            1,
        )


if __name__ == "__main__":
    unittest.main()
