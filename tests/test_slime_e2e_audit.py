from __future__ import annotations

import copy
import unittest

from compactionrl.advantages import SegmentSignals, cross_trajectory_gae, terminal_reward_vector
from scripts.audit_slime_e2e import audit_payloads


def fixture_payloads():
    kinds = ("execution", "summary", "execution")
    masks = ([1, 0, 1], [1, 1], [1, 0, 1])
    values = ([0.1, 0.0, 0.2], [0.3, 0.4], [0.2, 0.0, 0.1])
    signals = []
    for kind, mask, segment_values in zip(kinds, masks, values):
        optimized_values = tuple(value for value, enabled in zip(segment_values, mask) if enabled)
        signals.append(
            SegmentSignals(
                terminal_reward_vector(len(optimized_values), 1.0),
                optimized_values,
                kind,
            )
        )
    estimates = cross_trajectory_gae(signals, gamma=1.0, alpha=1.5)

    advantages = []
    returns = []
    samples = []
    for order, (kind, mask, segment_values, estimate) in enumerate(
        zip(kinds, masks, values, estimates)
    ):
        advantage_iter = iter(estimate.advantages)
        return_iter = iter(estimate.returns)
        advantages.append([next(advantage_iter) if enabled else 0.0 for enabled in mask])
        returns.append([next(return_iter) if enabled else 0.0 for enabled in mask])
        samples.append(
            {
                "rollout_id": 7,
                "index": 7000 + order,
                "status": "completed",
                "reward": 1.0,
                "response_length": len(mask),
                "loss_mask": list(mask),
                "rollout_log_probs": [-0.1] * len(mask),
                "metadata": {
                    "compactionrl_segment_kind": kind,
                    "compactionrl_segment_order": order,
                    "compactionrl_compactions_used": 1,
                },
            }
        )

    rollout_dump = {"rollout_id": 0, "samples": samples}
    train_dump = {
        "rollout_id": 0,
        "rank": 0,
        "rollout_data": {
            "rollout_ids": [7, 7, 7],
            "sample_indices": [7000, 7001, 7002],
            "loss_masks": [list(mask) for mask in masks],
            "values": [list(value) for value in values],
            "kl": [[0.0] * len(mask) for mask in masks],
            "rewards": [1.0, 1.0, 1.0],
            "advantages": advantages,
            "returns": returns,
            "metadata": [
                {"compactionrl_segment_kind": kind, "compactionrl_segment_order": order}
                for order, kind in enumerate(kinds)
            ],
        },
    }
    return rollout_dump, train_dump


class SlimeE2EAuditTests(unittest.TestCase):
    def test_complete_live_artifact_contract_passes(self) -> None:
        rollout_dump, train_dump = fixture_payloads()
        report = audit_payloads(
            rollout_dump,
            train_dump,
            grad_norms={"grad_norm_actor_0_0.pt": 0.8, "grad_norm_critic_0_0.pt": 0.4},
            checkpoint_files=["checkpoints/latest_checkpointed_iteration.txt"],
        )
        self.assertTrue(report["passed"], report["failed_checks"])
        self.assertEqual(report["summary"]["compact_logical_rollouts"], 1)
        self.assertLess(report["summary"]["max_advantage_error"], 1e-12)
        self.assertEqual(report["summary"]["positive_reward_samples"], 3)
        self.assertEqual(report["summary"]["reward_sample_count"], 3)

    def test_advantage_mismatch_fails_numerical_gate(self) -> None:
        rollout_dump, train_dump = fixture_payloads()
        broken = copy.deepcopy(train_dump)
        broken["rollout_data"]["advantages"][0][0] += 0.1
        report = audit_payloads(
            rollout_dump,
            broken,
            grad_norms={"actor": 0.8, "critic": 0.4},
            checkpoint_files=["latest_checkpointed_iteration.txt"],
        )
        self.assertFalse(report["passed"])
        self.assertIn("cross_trajectory_gae_numerical_parity", report["failed_checks"])

    def test_summary_loss_masked_arm_proves_sampling_without_training_sibling(self) -> None:
        rollout_dump, train_dump = fixture_payloads()
        rollout_dump["samples"] = [rollout_dump["samples"][0], rollout_dump["samples"][2]]
        rollout_dump["samples"][1]["metadata"]["compactionrl_prior_summary_sampled"] = True
        rollout_data = train_dump["rollout_data"]
        for key in (
            "rollout_ids",
            "sample_indices",
            "loss_masks",
            "values",
            "kl",
            "rewards",
            "metadata",
        ):
            rollout_data[key] = [rollout_data[key][0], rollout_data[key][2]]
        estimates = cross_trajectory_gae(
            [
                SegmentSignals((0.0, 1.0), (0.1, 0.2), "execution"),
                SegmentSignals((0.0, 1.0), (0.2, 0.1), "execution"),
            ],
            gamma=1.0,
            alpha=1.5,
        )
        rollout_data["advantages"] = [
            [estimates[0].advantages[0], 0.0, estimates[0].advantages[1]],
            [estimates[1].advantages[0], 0.0, estimates[1].advantages[1]],
        ]
        rollout_data["returns"] = [
            [estimates[0].returns[0], 0.0, estimates[0].returns[1]],
            [estimates[1].returns[0], 0.0, estimates[1].returns[1]],
        ]
        report = audit_payloads(
            rollout_dump,
            train_dump,
            grad_norms={"actor": 0.8, "critic": 0.4},
            checkpoint_files=["latest_checkpointed_iteration.txt"],
            train_summaries=False,
        )
        self.assertTrue(report["passed"], report["failed_checks"])
        names = {check["name"] for check in report["checks"] if check["passed"]}
        self.assertIn("summary_sampled_but_excluded_from_loss", names)

    def test_missing_live_summary_fails_compaction_gate(self) -> None:
        rollout_dump, train_dump = fixture_payloads()
        for sample in rollout_dump["samples"]:
            sample["metadata"]["compactionrl_segment_kind"] = "execution"
        report = audit_payloads(
            rollout_dump,
            train_dump,
            grad_norms={"actor": 0.8, "critic": 0.4},
            checkpoint_files=["latest_checkpointed_iteration.txt"],
        )
        self.assertFalse(report["passed"])
        self.assertIn("live_compaction_observed", report["failed_checks"])

    def test_truncated_trainable_sample_is_included_in_parity_join(self) -> None:
        rollout_dump, train_dump = fixture_payloads()
        rollout_dump["samples"].append(
            {
                "rollout_id": 8,
                "index": 8000,
                "status": "truncated",
                "reward": 0.0,
                "response_length": 2,
                "loss_mask": [1, 0],
                "rollout_log_probs": [-0.1, -0.1],
                "metadata": {
                    "compactionrl_segment_kind": "execution",
                    "compactionrl_segment_order": 0,
                    "compactionrl_compactions_used": 0,
                },
            }
        )
        rollout_data = train_dump["rollout_data"]
        estimate = cross_trajectory_gae(
            [SegmentSignals((0.0,), (0.2,), "execution")],
            gamma=1.0,
            alpha=1.5,
        )[0]
        rollout_data["rollout_ids"].append(8)
        rollout_data["sample_indices"].append(8000)
        rollout_data["loss_masks"].append([1, 0])
        rollout_data["values"].append([0.2, 0.0])
        rollout_data["kl"].append([0.0, 0.0])
        rollout_data["rewards"].append(0.0)
        rollout_data["advantages"].append([estimate.advantages[0], 0.0])
        rollout_data["returns"].append([estimate.returns[0], 0.0])
        rollout_data["metadata"].append(
            {"compactionrl_segment_kind": "execution", "compactionrl_segment_order": 0}
        )

        report = audit_payloads(
            rollout_dump,
            train_dump,
            grad_norms={"actor": 0.8, "critic": 0.4},
            checkpoint_files=["latest_checkpointed_iteration.txt"],
        )
        self.assertTrue(report["passed"], report["failed_checks"])
        self.assertEqual(report["summary"]["completed_samples"], 3)
        self.assertEqual(report["summary"]["trainable_samples"], 4)
        self.assertEqual(report["summary"]["audited_train_groups"], 2)


if __name__ == "__main__":
    unittest.main()
