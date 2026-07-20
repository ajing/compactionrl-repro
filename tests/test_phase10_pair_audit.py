from __future__ import annotations

import json
from pathlib import Path
import unittest

from scripts.audit_phase10_pair import audit_pair


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads(
    (ROOT / "configs" / "phase10_fidelity_admission.json").read_text(
        encoding="utf-8"
    )
)


def manifest(profile: str, threshold: float) -> dict:
    return {
        "seed": 199,
        "rollout_seed": 211,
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
        "prompt_data_sha256": PROTOCOL["dataset"]["ordered_plan_train_sha256"],
        "training_profile": profile,
        "actor_positive_reward_advantages_only": True,
        "actor_reward_threshold": threshold,
        "actor_requires_positive_reward": True,
        "summary_reward_mode": "ordered_plan_dense_failure_fidelity",
        "summary_reward_aggregation": "minimum",
    }


def curve(threshold: float) -> dict:
    return {
        "curve": [
            {
                "update": update,
                "actor_eligible_logical_rollouts": 0 if update < 12 else 2,
                "positive_logical_rollouts": 2,
                "actor_reward_threshold": threshold,
            }
            for update in range(36)
        ]
    }


def diagnostics() -> dict:
    return {
        "arms": {
            "run": {"actor_update_count": 24, "critic_update_count": 72}
        }
    }


def e2e() -> dict:
    return {
        "passed": True,
        "checks": [
            {"name": "cross_trajectory_gae_numerical_parity", "passed": True},
            {
                "name": "below_threshold_actor_advantages_masked_after_gae",
                "passed": True,
            },
        ],
    }


def reward_audit() -> dict:
    return {
        "passed": True,
        "errors": [],
        "compacted_logical_rollouts": 1728,
        "negative_shaped_rewards": 1300,
        "minimum_shaped_reward": -1.0,
        "maximum_shaped_reward": 1.0,
        "summary_fidelity_multiplier_distribution": {
            "successful": {"counts_at_or_above": {"1.00": 96}}
        },
    }


def intervention() -> dict:
    names = {
        "rollout_trajectories_identical_before_intervention",
        "train_sample_keys_identical",
        "raw_rewards_identical",
        "shaped_rewards_identical",
        "value_predictions_identical_before_actor_routing",
        "returns_identical_after_actor_routing",
        "actor_loss_masks_identical",
        "above_threshold_actor_advantages_unchanged",
        "candidate_at_or_below_threshold_actor_advantages_zero",
        "control_only_threshold_actor_signal_present",
        "candidate_below_threshold_critic_targets_preserved",
    }
    return {
        "passed": True,
        "checks": [{"name": name, "passed": True} for name in names],
        "summary": {
            "candidate_enabled_logical_rollouts": 2,
            "candidate_disabled_logical_rollouts": 46,
            "control_only_enabled_logical_rollouts": 3,
        },
    }


def evaluation(exact: float, tokens: float = 80.0) -> dict:
    return {
        "exact_match_rate": exact,
        "mean_summary_tokens": tokens,
        "invalid_command_rate": 0.0,
        "truncated_rate": 0.0,
        "early_submit_rate": 0.0,
    }


def summary(recall: float, invention: float, repetition: float) -> dict:
    return {
        "micro_milestone_recall": recall,
        "invented_plan_token_rate": invention,
        "repeated_plan_token_rate": repetition,
    }


def inputs() -> list[dict]:
    return [
        PROTOCOL,
        evaluation(0.4, 75.0),
        summary(0.5, 0.05, 0.2),
        manifest("ordered_plan_phase10_any_success", 0.0),
        curve(0.0),
        diagnostics(),
        e2e(),
        e2e(),
        reward_audit(),
        evaluation(0.8, 120.0),
        summary(0.95, 0.15, 0.9),
        manifest("ordered_plan_phase10_perfect_fidelity", 0.999),
        curve(0.999),
        diagnostics(),
        e2e(),
        e2e(),
        reward_audit(),
        evaluation(0.75, 100.0),
        summary(0.9, 0.05, 0.3),
        {"all_task_streams_match": True, "updates": 36, "logical_tasks": 1728},
        intervention(),
    ]


class Phase10PairAuditTests(unittest.TestCase):
    def test_passing_pair(self) -> None:
        report = audit_pair(*inputs())
        self.assertTrue(report["passed"], report["failed_checks"])
        self.assertEqual(
            report["perfect_fidelity_successful_training_trajectories"], 96
        )
        checks = {
            (item["arm"], item["name"]): item for item in report["checks"]
        }
        for arm in ("any_success", "perfect_fidelity"):
            self.assertEqual(
                checks[(arm, "audited_compacted_logical_rollouts")]["observed"],
                1728,
            )
            self.assertEqual(
                checks[(arm, "shaped_reward_range")]["observed"],
                [-1.0, 1.0],
            )

    def test_rejects_threshold_mismatch(self) -> None:
        values = inputs()
        values[11]["actor_reward_threshold"] = 0.9
        report = audit_pair(*values)
        self.assertFalse(report["passed"])
        self.assertIn(
            "pair:perfect_fidelity:configured_actor_threshold",
            report["failed_checks"],
        )

    def test_rejects_insufficient_repetition_reduction(self) -> None:
        values = inputs()
        values[18]["repeated_plan_token_rate"] = 0.8
        report = audit_pair(*values)
        self.assertFalse(report["passed"])
        self.assertIn(
            "paired_candidate_vs_any_success:perfect_fidelity:repeated_plan_token_rate_reduction",
            report["failed_checks"],
        )


if __name__ == "__main__":
    unittest.main()
