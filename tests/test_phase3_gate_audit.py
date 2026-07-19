from __future__ import annotations

import copy
import unittest

from scripts.audit_phase3_gate import audit_seed


def fixtures():
    protocol = {
        "name": "phase3",
        "training": {"critic_only_updates": 2},
        "training_gate_per_seed": {
            "minimum_reward_bearing_actor_batches": 2,
            "minimum_actor_optimizer_updates": 2,
            "critic_optimizer_updates": 8,
        },
        "dev_gate_per_seed": {
            "minimum_exact_match_rate_delta_vs_sft": 0.1,
            "minimum_summary_micro_recall_delta_vs_sft": 0.15,
            "maximum_invented_plan_token_rate_increase_vs_sft": 0.05,
            "maximum_invalid_command_rate": 0.0,
            "maximum_truncated_rate": 0.0,
            "maximum_early_submit_rate": 0.0,
        },
    }
    baseline_eval = {"exact_match_rate": 0.3}
    baseline_summary = {
        "micro_milestone_recall": 0.4,
        "invented_plan_token_rate": 0.02,
    }
    curve = {
        "curve": [
            {"update": 0, "positive_logical_rollouts": 1},
            {"update": 1, "positive_logical_rollouts": 0},
            {"update": 2, "positive_logical_rollouts": 1},
            {"update": 3, "positive_logical_rollouts": 2},
        ]
    }
    diagnostics = {"arms": {"run": {"actor_update_count": 2, "critic_update_count": 8}}}
    audit = {
        "passed": True,
        "checks": [
            {"name": "cross_trajectory_gae_numerical_parity", "passed": True}
        ],
    }
    candidate_eval = {
        "checkpoint_run_id": "candidate",
        "exact_match_rate": 0.5,
        "invalid_command_rate": 0.0,
        "truncated_rate": 0.0,
        "early_submit_rate": 0.0,
    }
    candidate_summary = {
        "micro_milestone_recall": 0.6,
        "invented_plan_token_rate": 0.06,
    }
    comparison = {"paired_exact_match": {"improved": 4, "regressed": 1}}
    return (
        protocol,
        baseline_eval,
        baseline_summary,
        curve,
        diagnostics,
        audit,
        candidate_eval,
        candidate_summary,
        comparison,
    )


class Phase3GateAuditTests(unittest.TestCase):
    def test_passing_seed(self) -> None:
        report = audit_seed(*fixtures())
        self.assertTrue(report["passed"], report["failed_checks"])
        self.assertEqual(report["summary"]["reward_bearing_actor_batches"], 2)

    def test_invention_regression_fails_only_dev(self) -> None:
        items = list(fixtures())
        items[7] = copy.deepcopy(items[7])
        items[7]["invented_plan_token_rate"] = 0.08
        report = audit_seed(*items)
        self.assertFalse(report["passed"])
        self.assertTrue(report["training_passed"])
        self.assertFalse(report["dev_passed"])
        self.assertIn(
            "invented_plan_token_rate_increase_vs_sft", report["failed_checks"]
        )

    def test_skip_final_requires_a_separate_actor_batch_gae_audit(self) -> None:
        items = list(fixtures())
        skip_audit = {"passed": True, "checks": []}
        items[5] = skip_audit
        report = audit_seed(*items)
        self.assertFalse(report["training_passed"])
        report = audit_seed(*items, actor_batch_audits=[fixtures()[5]])
        self.assertTrue(report["passed"], report["failed_checks"])


if __name__ == "__main__":
    unittest.main()
