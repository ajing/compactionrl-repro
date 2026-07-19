from __future__ import annotations

import json
from pathlib import Path
import unittest

from scripts.audit_phase7_pair import audit_pair


ROOT = Path(__file__).parents[1]


def manifest(profile: str, mode: str, aggregation):
    return {
        "seed": 163,
        "rollout_seed": 167,
        "rollout_batch_size": 48,
        "max_tokens_per_gpu": 2048,
        "actor_lr": 1e-6,
        "critic_lr": 3e-6,
        "kl_loss_coef": 0.0,
        "kl_loss_type": "k3",
        "warmstart_run_dir": "/results/runs/sft",
        "warmstart_iteration": 9,
        "source_commit": "abc",
        "source_tree_sha256": "tree",
        "prompt_data_sha256": "379abbe87e753fbf58c1e849d9d7751329a88ac20b63d26f08865980316368e7",
        "training_profile": profile,
        "summary_reward_mode": mode,
        "summary_reward_aggregation": aggregation,
        "actor_requires_positive_reward": True,
    }


def e2e_audit():
    return {
        "passed": True,
        "checks": [
            {"name": "cross_trajectory_gae_numerical_parity", "passed": True}
        ],
    }


class Phase8PairAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.protocol = json.loads(
            (ROOT / "configs" / "phase8_dense_failure_fidelity.json").read_text(
                encoding="utf-8"
            )
        )
        self.curve = {
            "curve": [
                {
                    "update": update,
                    "positive_logical_rollouts": 1 if update >= 12 else 0,
                }
                for update in range(36)
            ]
        }
        self.diagnostics = {
            "arms": {"run": {"actor_update_count": 24, "critic_update_count": 72}}
        }
        self.baseline_eval = {
            "exact_match_rate": 0.3,
            "mean_summary_tokens": 70.0,
            "invalid_command_rate": 0.0,
            "truncated_rate": 0.0,
            "early_submit_rate": 0.0,
        }
        self.control_eval = {
            "exact_match_rate": 0.8,
            "mean_summary_tokens": 150.0,
            "invalid_command_rate": 0.0,
            "truncated_rate": 0.0,
            "early_submit_rate": 0.0,
        }
        self.candidate_eval = {
            "exact_match_rate": 0.78,
            "mean_summary_tokens": 90.0,
            "invalid_command_rate": 0.0,
            "truncated_rate": 0.0,
            "early_submit_rate": 0.0,
        }
        self.baseline_summary = {
            "micro_milestone_recall": 0.4,
            "invented_plan_token_rate": 0.02,
            "repeated_plan_token_rate": 0.1,
        }
        self.control_summary = {
            "micro_milestone_recall": 0.9,
            "invented_plan_token_rate": 0.15,
            "repeated_plan_token_rate": 0.9,
        }
        self.candidate_summary = {
            "micro_milestone_recall": 0.88,
            "invented_plan_token_rate": 0.03,
            "repeated_plan_token_rate": 0.15,
        }
        self.reward_audit = {
            "passed": True,
            "compacted_logical_rollouts": 1728,
            "summary_segments": 2700,
            "reward_modes": ["ordered_plan_dense_failure_fidelity"],
            "negative_shaped_rewards": 1200,
            "minimum_shaped_reward": -1.0,
            "maximum_shaped_reward": 1.0,
            "errors": [],
        }
        self.stream = {
            "all_task_streams_match": True,
            "updates": 36,
            "logical_tasks": 1728,
        }

    def run_audit(self):
        return audit_pair(
            self.protocol,
            self.baseline_eval,
            self.baseline_summary,
            manifest("ordered_plan_phase8_reward_gated", "none", None),
            self.curve,
            self.diagnostics,
            e2e_audit(),
            e2e_audit(),
            self.control_eval,
            self.control_summary,
            manifest(
                "ordered_plan_phase8_dense_failure_fidelity",
                "ordered_plan_dense_failure_fidelity",
                "minimum",
            ),
            self.curve,
            self.diagnostics,
            e2e_audit(),
            e2e_audit(),
            self.reward_audit,
            self.candidate_eval,
            self.candidate_summary,
            self.stream,
        )

    def test_passing_pair(self) -> None:
        result = self.run_audit()
        self.assertTrue(result["passed"])

    def test_negative_signal_is_required(self) -> None:
        self.reward_audit["negative_shaped_rewards"] = 499
        result = self.run_audit()
        self.assertFalse(result["passed"])
        self.assertIn(
            "reward_audit:fidelity_reward:negative_failure_signal_observed",
            result["failed_checks"],
        )

    def test_dense_reward_mode_is_required(self) -> None:
        self.reward_audit["reward_modes"] = ["ordered_plan_fidelity"]
        result = self.run_audit()
        self.assertFalse(result["passed"])
        self.assertIn(
            "reward_audit:fidelity_reward:reward_mode",
            result["failed_checks"],
        )


if __name__ == "__main__":
    unittest.main()
