from __future__ import annotations

import copy
import unittest

from scripts.audit_phase4_pair import audit_pair


def fixtures():
    protocol = {
        "name": "phase4",
        "shared_training": {
            "critic_only_updates": 2,
            "total_updates": 4,
            "actor_phase_batches": 2,
            "rollout_batch_size": 2,
        },
        "seed_pairs": [{"order": 1, "training_seed": 1, "rollout_seed": 2}],
        "training_gate_per_arm": {
            "minimum_reward_bearing_actor_batches": 2,
            "minimum_actor_optimizer_updates": 2,
            "critic_optimizer_updates": 8,
        },
        "dev_gate_per_arm_vs_sft": {
            "minimum_exact_match_rate_delta": 0.1,
            "minimum_summary_micro_recall_delta": 0.15,
            "maximum_invented_plan_token_rate_increase": 0.05,
            "maximum_repeated_plan_token_rate_increase": 0.2,
            "maximum_invalid_command_rate": 0.0,
            "maximum_truncated_rate": 0.0,
            "maximum_early_submit_rate": 0.0,
        },
        "paired_kl_gate_vs_no_kl": {
            "maximum_exact_match_rate_regression": 0.05,
            "maximum_summary_micro_recall_regression": 0.05,
            "maximum_invented_plan_token_rate_regression": 0.0,
            "maximum_mean_summary_token_increase": 10.0,
            "minimum_improvement_in_invention_or_repetition_rate": 0.05,
        },
    }
    baseline_eval = {"exact_match_rate": 0.3}
    baseline_summary = {
        "micro_milestone_recall": 0.4,
        "invented_plan_token_rate": 0.02,
        "repeated_plan_token_rate": 0.05,
    }
    base_manifest = {
        "seed": 1,
        "rollout_seed": 2,
        "training_profile": "phase4",
        "rollout_batch_size": 24,
        "actor_lr": 1e-6,
        "critic_lr": 3e-6,
        "warmstart_run_dir": "warm",
        "warmstart_iteration": 9,
        "source_commit": "abc",
        "source_tree_sha256": "def",
    }
    no_manifest = {**base_manifest, "kl_loss_coef": 0.0}
    kl_manifest = {**base_manifest, "kl_loss_coef": 0.01}
    curve = {
        "curve": [
            {"update": 0, "positive_logical_rollouts": 0},
            {"update": 1, "positive_logical_rollouts": 1},
            {"update": 2, "positive_logical_rollouts": 1},
            {"update": 3, "positive_logical_rollouts": 2},
        ]
    }
    diagnostics = {"arms": {"run": {"actor_update_count": 2, "critic_update_count": 8}}}
    kl_diagnostics = copy.deepcopy(diagnostics)
    kl_diagnostics["arms"]["run"]["actor_training"] = {
        "objective_parity": {
            "passed": True,
            "checked_updates": 2,
            "expected_kl_loss_coefficient": 0.01,
        }
    }
    audit = {
        "passed": True,
        "checks": [{"name": "cross_trajectory_gae_numerical_parity", "passed": True}],
    }
    no_eval = {
        "exact_match_rate": 0.55,
        "mean_summary_tokens": 80.0,
        "invalid_command_rate": 0.0,
        "truncated_rate": 0.0,
        "early_submit_rate": 0.0,
    }
    kl_eval = {**no_eval, "exact_match_rate": 0.52, "mean_summary_tokens": 82.0}
    no_summary = {
        "micro_milestone_recall": 0.7,
        "invented_plan_token_rate": 0.06,
        "repeated_plan_token_rate": 0.24,
    }
    kl_summary = {
        "micro_milestone_recall": 0.68,
        "invented_plan_token_rate": 0.04,
        "repeated_plan_token_rate": 0.16,
    }
    stream_comparison = {
        "all_task_streams_match": True,
        "updates": 4,
        "logical_tasks": 8,
    }
    return (
        protocol,
        baseline_eval,
        baseline_summary,
        no_manifest,
        curve,
        diagnostics,
        audit,
        audit,
        no_eval,
        no_summary,
        kl_manifest,
        curve,
        kl_diagnostics,
        audit,
        audit,
        kl_eval,
        kl_summary,
        stream_comparison,
    )


class Phase4PairAuditTests(unittest.TestCase):
    def test_passing_pair(self) -> None:
        report = audit_pair(*fixtures())
        self.assertTrue(report["passed"], report["failed_checks"])

    def test_kl_capability_regression_fails(self) -> None:
        items = list(fixtures())
        items[15] = copy.deepcopy(items[15])
        items[15]["exact_match_rate"] = 0.40
        report = audit_pair(*items)
        self.assertFalse(report["passed"])
        self.assertIn(
            "paired_kl_vs_no_kl:kl_001:exact_match_rate_delta_kl_minus_no_kl",
            report["failed_checks"],
        )

    def test_manifest_mismatch_fails(self) -> None:
        items = list(fixtures())
        items[10] = copy.deepcopy(items[10])
        items[10]["rollout_seed"] = 99
        report = audit_pair(*items)
        self.assertFalse(report["passed"])
        self.assertIn("pair:both:matched_run_manifests", report["failed_checks"])

    def test_task_stream_mismatch_fails(self) -> None:
        items = list(fixtures())
        items[17] = copy.deepcopy(items[17])
        items[17]["all_task_streams_match"] = False
        report = audit_pair(*items)
        self.assertFalse(report["passed"])
        self.assertIn("pair:both:matched_logical_task_streams", report["failed_checks"])

    def test_unregistered_seed_pair_fails(self) -> None:
        items = list(fixtures())
        items[0] = copy.deepcopy(items[0])
        items[0]["seed_pairs"][0]["training_seed"] = 99
        report = audit_pair(*items)
        self.assertFalse(report["passed"])
        self.assertIn("pair:both:preregistered_seed_pair", report["failed_checks"])

    def test_kl_objective_mismatch_fails(self) -> None:
        items = list(fixtures())
        items[12] = copy.deepcopy(items[12])
        items[12]["arms"]["run"]["actor_training"]["objective_parity"][
            "passed"
        ] = False
        report = audit_pair(*items)
        self.assertFalse(report["passed"])
        self.assertIn(
            "training:kl_001:actor_loss_matches_pg_plus_configured_kl",
            report["failed_checks"],
        )


if __name__ == "__main__":
    unittest.main()
