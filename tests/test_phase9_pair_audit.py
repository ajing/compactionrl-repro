from __future__ import annotations

import json
from pathlib import Path
import unittest

from scripts.audit_phase9_pair import audit_pair


ROOT = Path(__file__).parents[1]


def manifest(profile: str, positive_only: bool):
    return {
        "seed": 181,
        "rollout_seed": 191,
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
        "prompt_data_sha256": "15628f7c651045aed61abc43deb1cf51b2bde2ba42e429524cdd5544a7cfdefe",
        "training_profile": profile,
        "actor_positive_reward_advantages_only": positive_only,
        "actor_requires_positive_reward": True,
        "summary_reward_mode": "ordered_plan_dense_failure_fidelity",
        "summary_reward_aggregation": "minimum",
    }


def e2e_audit(*, positive_only: bool = False):
    checks = [
        {"name": "cross_trajectory_gae_numerical_parity", "passed": True}
    ]
    if positive_only:
        checks.extend(
            [
                {
                    "name": "zero_reward_actor_advantages_masked_after_gae",
                    "passed": True,
                },
                {
                    "name": "nonpositive_reward_actor_advantages_masked_after_gae",
                    "passed": True,
                },
                {
                    "name": "raw_reward_aligned_with_saved_logical_trajectory",
                    "passed": True,
                },
            ]
        )
    return {"passed": True, "checks": checks}


def intervention_audit():
    names = (
        "rollout_trajectories_identical_before_intervention",
        "train_sample_keys_identical",
        "raw_rewards_identical",
        "shaped_rewards_identical",
        "value_predictions_identical_before_actor_routing",
        "returns_identical_after_actor_routing",
        "actor_loss_masks_identical",
        "mixed_positive_and_nonpositive_logical_rollouts_present",
        "positive_actor_advantages_unchanged",
        "candidate_nonpositive_actor_advantages_zero",
        "control_nonpositive_actor_signal_present",
        "candidate_nonpositive_critic_targets_preserved",
    )
    return {
        "passed": True,
        "checks": [{"name": name, "passed": True} for name in names],
        "summary": {
            "positive_logical_rollouts": 2,
            "nonpositive_logical_rollouts": 46,
        },
    }


class Phase9PairAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.protocol = json.loads(
            (ROOT / "configs" / "phase9_dense_actor_routing.json").read_text(
                encoding="utf-8"
            )
        )
        self.curve = {
            "curve": [
                {
                    "update": update,
                    "positive_logical_rollouts": 2 if update >= 12 else 0,
                }
                for update in range(36)
            ]
        }
        self.diagnostics = {
            "arms": {"run": {"actor_update_count": 24, "critic_update_count": 72}}
        }
        self.baseline_eval = {
            "exact_match_rate": 0.4,
            "mean_summary_tokens": 70.0,
            "invalid_command_rate": 0.0,
            "truncated_rate": 0.0,
            "early_submit_rate": 0.0,
        }
        self.baseline_summary = {
            "micro_milestone_recall": 0.5,
            "invented_plan_token_rate": 0.05,
            "repeated_plan_token_rate": 0.1,
        }
        self.batch_eval = {
            "exact_match_rate": 0.05,
            "mean_summary_tokens": 4.0,
            "invalid_command_rate": 0.0,
            "truncated_rate": 0.0,
            "early_submit_rate": 0.0,
        }
        self.batch_summary = {
            "micro_milestone_recall": 0.02,
            "invented_plan_token_rate": 0.0,
            "repeated_plan_token_rate": 0.0,
        }
        self.positive_eval = {
            "exact_match_rate": 0.8,
            "mean_summary_tokens": 90.0,
            "invalid_command_rate": 0.0,
            "truncated_rate": 0.0,
            "early_submit_rate": 0.0,
        }
        self.positive_summary = {
            "micro_milestone_recall": 0.9,
            "invented_plan_token_rate": 0.08,
            "repeated_plan_token_rate": 0.2,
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
            manifest("ordered_plan_phase9_dense_signed", False),
            self.curve,
            self.diagnostics,
            e2e_audit(),
            e2e_audit(),
            self.reward_audit,
            self.batch_eval,
            self.batch_summary,
            manifest("ordered_plan_phase9_dense_positive_advantages", True),
            self.curve,
            self.diagnostics,
            e2e_audit(positive_only=True),
            e2e_audit(),
            self.reward_audit,
            self.positive_eval,
            self.positive_summary,
            self.stream,
            intervention_audit(),
        )

    def test_passing_pair(self) -> None:
        result = self.run_audit()
        self.assertTrue(result["passed"], result["failed_checks"])

    def test_candidate_actor_routing_audit_is_required(self) -> None:
        original = e2e_audit
        result = audit_pair(
            self.protocol,
            self.baseline_eval,
            self.baseline_summary,
            manifest("ordered_plan_phase9_dense_signed", False),
            self.curve,
            self.diagnostics,
            original(),
            original(),
            self.reward_audit,
            self.batch_eval,
            self.batch_summary,
            manifest("ordered_plan_phase9_dense_positive_advantages", True),
            self.curve,
            self.diagnostics,
            original(),
            original(),
            self.reward_audit,
            self.positive_eval,
            self.positive_summary,
            self.stream,
            intervention_audit(),
        )
        self.assertFalse(result["passed"])
        self.assertIn(
            "actor_routing:positive_advantages:nonpositive_actor_advantages_masked_after_gae",
            result["failed_checks"],
        )

    def test_cross_arm_tensor_audit_is_required(self) -> None:
        broken = intervention_audit()
        broken["passed"] = False
        broken["checks"][-1]["passed"] = False
        result = audit_pair(
            self.protocol,
            self.baseline_eval,
            self.baseline_summary,
            manifest("ordered_plan_phase9_dense_signed", False),
            self.curve,
            self.diagnostics,
            e2e_audit(),
            e2e_audit(),
            self.reward_audit,
            self.batch_eval,
            self.batch_summary,
            manifest("ordered_plan_phase9_dense_positive_advantages", True),
            self.curve,
            self.diagnostics,
            e2e_audit(positive_only=True),
            e2e_audit(),
            self.reward_audit,
            self.positive_eval,
            self.positive_summary,
            self.stream,
            broken,
        )
        self.assertFalse(result["passed"])
        self.assertIn(
            "actor_routing:positive_advantages:cross_arm_actor_only_tensor_intervention",
            result["failed_checks"],
        )

    def test_control_is_not_required_to_beat_sft(self) -> None:
        result = self.run_audit()
        self.assertFalse(
            any(
                check["section"] == "candidate_dev_vs_sft"
                and check["arm"] == "batch_gate"
                for check in result["checks"]
            )
        )


if __name__ == "__main__":
    unittest.main()
