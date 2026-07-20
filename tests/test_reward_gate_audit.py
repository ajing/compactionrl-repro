from __future__ import annotations

import copy
import unittest

from scripts.audit_reward_gated_skip import audit_skip


def fixtures():
    manifest = {
        "training_profile": "ordered_plan_phase2_reward_gated",
        "actor_requires_positive_reward": True,
        "deterministic_training": True,
        "environment": {"NUM_CRITIC_ONLY_STEPS": "12"},
    }
    curve = {
        "curve": [
            {
                "update": 19,
                "positive_logical_rollouts": 0,
                "actor_eligible_logical_rollouts": 0,
                "logical_rollouts": 1,
            }
        ]
    }
    diagnostics = {
        "arms": {"run": {"actor_update_count": 0, "critic_update_count": 2}}
    }
    rollout = {
        "samples": [
            {
                "rollout_id": 1,
                "reward": 0.0,
                "metadata": {
                    "compactionrl_segment_kind": "execution",
                    "compactionrl_compactions_used": 1,
                },
            },
            {
                "rollout_id": 1,
                "reward": 0.0,
                "metadata": {
                    "compactionrl_segment_kind": "summary",
                    "compactionrl_compactions_used": 1,
                },
            },
        ]
    }
    log = "\n".join(
        [
            "actor > running in deterministic mode",
            "critic > running in deterministic mode",
            "{'train/critic-value_loss': 0.2, 'train/critic-grad_norm': 1.0}",
            "{'train/critic-value_loss': 0.1, 'train/critic-grad_norm': 0.5}",
        ]
    )
    return manifest, curve, diagnostics, rollout, log


class RewardGateAuditTests(unittest.TestCase):
    def test_valid_actor_skip_passes(self) -> None:
        manifest, curve, diagnostics, rollout, log = fixtures()
        report = audit_skip(
            manifest,
            curve,
            diagnostics,
            rollout,
            grad_norms={"grad_norm_critic_19_0.pt": 0.5},
            tracker_values={"actor": "19", "critic": "19"},
            train_log=log,
            rollout_id=19,
            expected_critic_updates=2,
        )
        self.assertTrue(report["passed"], report["failed_checks"])
        self.assertEqual(
            report["summary"]["gae_parity_status"],
            "not_available_actor_train_dump_absent",
        )

    def test_positive_reward_or_actor_gradient_fails(self) -> None:
        manifest, curve, diagnostics, rollout, log = fixtures()
        broken_rollout = copy.deepcopy(rollout)
        for sample in broken_rollout["samples"]:
            sample["reward"] = 1.0
        report = audit_skip(
            manifest,
            curve,
            diagnostics,
            broken_rollout,
            grad_norms={"actor": 0.2, "critic": 0.5},
            tracker_values={"actor": "19", "critic": "19"},
            train_log=log,
            rollout_id=19,
            expected_critic_updates=2,
        )
        self.assertFalse(report["passed"])
        self.assertIn(
            "rollout_batch_has_no_actor_eligible_reward", report["failed_checks"]
        )
        self.assertIn("actor_gradient_artifact_absent", report["failed_checks"])

    def test_positive_advantage_reward_gated_profiles_pass_manifest_check(self) -> None:
        for profile in (
            "ordered_plan_phase5_reward_gated",
            "ordered_plan_phase5_positive_advantages",
            "ordered_plan_phase6_reward_gated",
            "ordered_plan_phase6_positive_advantages",
            "ordered_plan_phase7_reward_gated",
            "ordered_plan_phase7_fidelity_reward",
            "ordered_plan_phase8_reward_gated",
            "ordered_plan_phase8_dense_failure_fidelity",
            "ordered_plan_phase9_dense_signed",
            "ordered_plan_phase9_dense_positive_advantages",
            "ordered_plan_phase10_any_success",
            "ordered_plan_phase10_perfect_fidelity",
        ):
            with self.subTest(profile=profile):
                manifest, curve, diagnostics, rollout, log = fixtures()
                manifest["training_profile"] = profile
                report = audit_skip(
                    manifest,
                    curve,
                    diagnostics,
                    rollout,
                    grad_norms={"grad_norm_critic_19_0.pt": 0.5},
                    tracker_values={"actor": "19", "critic": "19"},
                    train_log=log,
                    rollout_id=19,
                    expected_critic_updates=2,
                )
                self.assertTrue(report["passed"], report["failed_checks"])

    def test_final_skip_allows_earlier_reward_bearing_actor_updates(self) -> None:
        manifest, curve, diagnostics, rollout, log = fixtures()
        manifest["training_profile"] = "ordered_plan_phase4_reward_gated"
        curve["curve"] = [
            {
                "update": 12,
                "positive_logical_rollouts": 2,
                "actor_eligible_logical_rollouts": 2,
            },
            {
                "update": 13,
                "positive_logical_rollouts": 0,
                "actor_eligible_logical_rollouts": 0,
            },
        ]
        diagnostics["arms"]["run"] = {
            "actor_update_count": 1,
            "critic_update_count": 2,
        }
        report = audit_skip(
            manifest,
            curve,
            diagnostics,
            rollout,
            grad_norms={"grad_norm_critic_13_0.pt": 0.5},
            tracker_values={"actor": "13", "critic": "13"},
            train_log=log,
            rollout_id=13,
            expected_critic_updates=2,
        )
        self.assertTrue(report["passed"], report["failed_checks"])

        diagnostics["arms"]["run"]["actor_update_count"] = 2
        broken = audit_skip(
            manifest,
            curve,
            diagnostics,
            rollout,
            grad_norms={"grad_norm_critic_13_0.pt": 0.5},
            tracker_values={"actor": "13", "critic": "13"},
            train_log=log,
            rollout_id=13,
            expected_critic_updates=2,
        )
        self.assertFalse(broken["passed"])
        self.assertIn(
            "actor_optimizer_update_count_matches_reward_bearing_actor_batches",
            broken["failed_checks"],
        )


if __name__ == "__main__":
    unittest.main()
