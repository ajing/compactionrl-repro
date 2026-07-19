from __future__ import annotations

import copy
import unittest

from scripts.audit_phase5_pair import audit_pair


def fixtures():
    protocol = {
        "name": "phase5",
        "shared_training": {
            "critic_only_updates": 2,
            "total_updates": 4,
            "actor_phase_batches": 2,
            "rollout_batch_size": 2,
        },
        "paired_arms": [
            {
                "name": "batch_gate",
                "training_profile": "ordered_plan_phase5_reward_gated",
                "actor_positive_reward_advantages_only": False,
            },
            {
                "name": "positive_advantages",
                "training_profile": "ordered_plan_phase5_positive_advantages",
                "actor_positive_reward_advantages_only": True,
            },
        ],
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
        "paired_positive_gate_vs_batch_gate": {
            "maximum_exact_match_rate_regression": 0.05,
            "maximum_summary_micro_recall_regression": 0.05,
            "maximum_invented_plan_token_rate_regression": 0.0,
            "maximum_repeated_plan_token_rate_regression": 0.0,
            "maximum_mean_summary_token_increase": 10.0,
            "minimum_best_exact_or_recall_improvement": 0.05,
        },
    }
    baseline_eval = {"exact_match_rate": 0.3}
    baseline_summary = {
        "micro_milestone_recall": 0.4,
        "invented_plan_token_rate": 0.02,
        "repeated_plan_token_rate": 0.05,
    }
    shared_manifest = {
        "seed": 1,
        "rollout_seed": 2,
        "rollout_batch_size": 2,
        "actor_lr": 1e-6,
        "critic_lr": 3e-6,
        "kl_loss_coef": 0.0,
        "kl_loss_type": "k3",
        "warmstart_run_dir": "warm",
        "warmstart_iteration": 9,
        "source_commit": "abc",
        "source_tree_sha256": "def",
        "actor_requires_positive_reward": True,
    }
    batch_manifest = {
        **shared_manifest,
        "training_profile": "ordered_plan_phase5_reward_gated",
        "actor_positive_reward_advantages_only": False,
    }
    positive_manifest = {
        **shared_manifest,
        "training_profile": "ordered_plan_phase5_positive_advantages",
        "actor_positive_reward_advantages_only": True,
    }
    curve = {
        "curve": [
            {"update": 0, "positive_logical_rollouts": 0},
            {"update": 1, "positive_logical_rollouts": 1},
            {"update": 2, "positive_logical_rollouts": 1},
            {"update": 3, "positive_logical_rollouts": 2},
        ]
    }
    diagnostics = {
        "arms": {"run": {"actor_update_count": 2, "critic_update_count": 8}}
    }
    batch_audit = {
        "passed": True,
        "checks": [
            {"name": "cross_trajectory_gae_numerical_parity", "passed": True}
        ],
    }
    positive_audit = copy.deepcopy(batch_audit)
    positive_audit["checks"].append(
        {
            "name": "zero_reward_actor_advantages_masked_after_gae",
            "passed": True,
        }
    )
    batch_eval = {
        "exact_match_rate": 0.55,
        "mean_summary_tokens": 80.0,
        "invalid_command_rate": 0.0,
        "truncated_rate": 0.0,
        "early_submit_rate": 0.0,
    }
    positive_eval = {
        **batch_eval,
        "exact_match_rate": 0.65,
        "mean_summary_tokens": 78.0,
    }
    batch_summary = {
        "micro_milestone_recall": 0.7,
        "invented_plan_token_rate": 0.06,
        "repeated_plan_token_rate": 0.12,
    }
    positive_summary = {
        "micro_milestone_recall": 0.78,
        "invented_plan_token_rate": 0.04,
        "repeated_plan_token_rate": 0.08,
    }
    stream = {
        "all_task_streams_match": True,
        "updates": 4,
        "logical_tasks": 8,
    }
    return (
        protocol,
        baseline_eval,
        baseline_summary,
        batch_manifest,
        curve,
        diagnostics,
        batch_audit,
        batch_audit,
        batch_eval,
        batch_summary,
        positive_manifest,
        curve,
        diagnostics,
        positive_audit,
        positive_audit,
        positive_eval,
        positive_summary,
        stream,
    )


class Phase5PairAuditTests(unittest.TestCase):
    def test_passing_pair(self) -> None:
        report = audit_pair(*fixtures())
        self.assertTrue(report["passed"], report["failed_checks"])

    def test_positive_mask_audit_is_required(self) -> None:
        items = list(fixtures())
        items[13] = copy.deepcopy(items[13])
        items[13]["checks"][1]["passed"] = False
        report = audit_pair(*items)
        self.assertFalse(report["passed"])
        self.assertIn(
            "training:positive_advantages:zero_reward_actor_advantages_masked",
            report["failed_checks"],
        )

    def test_control_profile_mismatch_fails(self) -> None:
        items = list(fixtures())
        items[3] = copy.deepcopy(items[3])
        items[3]["actor_positive_reward_advantages_only"] = True
        report = audit_pair(*items)
        self.assertFalse(report["passed"])
        self.assertIn(
            "pair:batch_gate:configured_actor_control", report["failed_checks"]
        )

    def test_required_capability_improvement_is_enforced(self) -> None:
        items = list(fixtures())
        items[15] = copy.deepcopy(items[15])
        items[15]["exact_match_rate"] = items[8]["exact_match_rate"]
        items[16] = copy.deepcopy(items[16])
        items[16]["micro_milestone_recall"] = items[9][
            "micro_milestone_recall"
        ]
        report = audit_pair(*items)
        self.assertFalse(report["passed"])
        self.assertIn(
            "paired_positive_vs_batch:positive_advantages:best_exact_or_recall_improvement",
            report["failed_checks"],
        )

    def test_task_stream_mismatch_fails(self) -> None:
        items = list(fixtures())
        items[17] = copy.deepcopy(items[17])
        items[17]["all_task_streams_match"] = False
        report = audit_pair(*items)
        self.assertFalse(report["passed"])
        self.assertIn(
            "pair:both:matched_logical_task_streams", report["failed_checks"]
        )

    def test_required_preregistered_training_hash_rejects_matched_wrong_data(self) -> None:
        items = list(fixtures())
        items[0] = copy.deepcopy(items[0])
        items[0]["dataset"] = {
            "ordered_plan_train_sha256": "expected",
            "require_run_manifest_sha256": True,
        }
        for index in (3, 10):
            items[index] = copy.deepcopy(items[index])
            items[index]["prompt_data_sha256"] = "same-but-wrong"
        report = audit_pair(*items)
        self.assertFalse(report["passed"])
        self.assertIn(
            "pair:both:training_data_matches_preregistration",
            report["failed_checks"],
        )

    def test_required_packing_cap_rejects_matched_wrong_value(self) -> None:
        items = list(fixtures())
        items[0] = copy.deepcopy(items[0])
        items[0]["shared_training"]["max_tokens_per_gpu"] = 2048
        for index in (3, 10):
            items[index] = copy.deepcopy(items[index])
            items[index]["max_tokens_per_gpu"] = 4096
        report = audit_pair(*items)
        self.assertFalse(report["passed"])
        self.assertIn(
            "pair:both:packing_matches_preregistration",
            report["failed_checks"],
        )


if __name__ == "__main__":
    unittest.main()
