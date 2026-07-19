from __future__ import annotations

import json
from pathlib import Path
import unittest

from scripts.audit_phase7_pair import audit_pair


ROOT = Path(__file__).parents[1]


def manifest(profile: str, mode: str, aggregation):
    return {
        "seed": 137,
        "rollout_seed": 139,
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
        "prompt_data_sha256": "f61bfc678c35e262a426684dc65490fa8d334c34fae232cfe7fd23518d6e5b18",
        "training_profile": profile,
        "summary_reward_mode": mode,
        "summary_reward_aggregation": aggregation,
        "actor_requires_positive_reward": True,
    }


def audit():
    return {
        "passed": True,
        "checks": [
            {"name": "cross_trajectory_gae_numerical_parity", "passed": True}
        ],
    }


class Phase7PairAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.protocol = json.loads(
            (ROOT / "configs" / "phase7_fidelity_reward.json").read_text(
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
            "compacted_logical_rollouts": 100,
            "summary_segments": 150,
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
            manifest("ordered_plan_phase7_reward_gated", "none", None),
            self.curve,
            self.diagnostics,
            audit(),
            audit(),
            self.control_eval,
            self.control_summary,
            manifest(
                "ordered_plan_phase7_fidelity_reward",
                "ordered_plan_fidelity",
                "minimum",
            ),
            self.curve,
            self.diagnostics,
            audit(),
            audit(),
            self.reward_audit,
            self.candidate_eval,
            self.candidate_summary,
            self.stream,
        )

    def test_passing_pair(self) -> None:
        result = self.run_audit()
        self.assertTrue(result["passed"])
        self.assertEqual(result["failed_checks"], [])

    def test_reward_reconstruction_is_required(self) -> None:
        self.reward_audit = {
            **self.reward_audit,
            "passed": False,
            "errors": [{"error": "shaped_reward_mismatch"}],
        }
        result = self.run_audit()
        self.assertFalse(result["passed"])
        self.assertIn(
            "reward_audit:fidelity_reward:scalar_reward_reconstruction",
            result["failed_checks"],
        )


if __name__ == "__main__":
    unittest.main()
