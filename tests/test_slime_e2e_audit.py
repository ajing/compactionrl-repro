from __future__ import annotations

import copy
import unittest

from compactionrl.advantages import (
    SegmentSignals,
    cross_trajectory_gae,
    stitched_trajectory_gae,
    terminal_reward_vector,
)
from scripts.audit_slime_e2e import (
    audit_payloads,
    critic_update_metrics,
    deterministic_training_marker_count,
)
from integrations.slime.rollout import deterministic_sampling_seed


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
                    "task_id": "fixture-task",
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


def zero_reward_payloads():
    rollout_dump, train_dump = fixture_payloads()
    rollout_data = train_dump["rollout_data"]
    rollout_data["rewards"] = [0.0, 0.0, 0.0]
    signals = []
    for kind, mask, values in zip(
        ("execution", "summary", "execution"),
        rollout_data["loss_masks"],
        rollout_data["values"],
    ):
        optimized_values = tuple(
            value for value, enabled in zip(values, mask) if enabled
        )
        signals.append(
            SegmentSignals(
                terminal_reward_vector(len(optimized_values), 0.0),
                optimized_values,
                kind,
            )
        )
    estimates = cross_trajectory_gae(signals, gamma=1.0, alpha=1.5)
    for position, (mask, estimate) in enumerate(
        zip(rollout_data["loss_masks"], estimates)
    ):
        advantage_iter = iter(estimate.advantages)
        return_iter = iter(estimate.returns)
        rollout_data["advantages"][position] = [
            next(advantage_iter) if enabled else 0.0 for enabled in mask
        ]
        rollout_data["returns"][position] = [
            next(return_iter) if enabled else 0.0 for enabled in mask
        ]
        rollout_dump["samples"][position]["reward"] = 0.0
    return rollout_dump, train_dump


def positive_trajectory_actor_mask_payloads():
    zero_rollout, zero_train = zero_reward_payloads()
    positive_rollout, positive_train = fixture_payloads()
    for sample in positive_rollout["samples"]:
        sample["rollout_id"] = 8
        sample["index"] += 1000
    positive_data = positive_train["rollout_data"]
    positive_data["rollout_ids"] = [8, 8, 8]
    positive_data["sample_indices"] = [8000, 8001, 8002]

    zero_data = zero_train["rollout_data"]
    for position, advantages in enumerate(zero_data["advantages"]):
        zero_data["advantages"][position] = [0.0] * len(advantages)
    zero_data["raw_reward"] = [0.0, 0.0, 0.0]
    positive_data["raw_reward"] = [0.0, 0.0, 1.0]

    merged = {
        field: copy.deepcopy(zero_data[field]) + copy.deepcopy(positive_data[field])
        for field in zero_data
    }
    return (
        {
            "rollout_id": 0,
            "samples": zero_rollout["samples"] + positive_rollout["samples"],
        },
        {"rollout_id": 0, "rank": 0, "rollout_data": merged},
    )


class SlimeE2EAuditTests(unittest.TestCase):
    def test_deterministic_request_seed_contract_passes_and_detects_tampering(
        self,
    ) -> None:
        rollout_dump, train_dump = fixture_payloads()
        request_positions = (("action", 0), ("summary", 0), ("action", 1))
        for sample, (kind, index) in zip(
            rollout_dump["samples"], request_positions
        ):
            metadata = sample["metadata"]
            seed = deterministic_sampling_seed(
                base_seed=42,
                rollout_id=7,
                task_id="fixture-task",
                generation_kind=kind,
                generation_index=index,
            )
            metadata.update(
                {
                    "compactionrl_deterministic_sampling": True,
                    "compactionrl_sampling_seed_base": 42,
                    "compactionrl_sampling_seeds": [
                        {
                            "base_seed": 42,
                            "generation_kind": kind,
                            "generation_index": index,
                            "seed": seed,
                        }
                    ],
                }
            )
        report = audit_payloads(
            rollout_dump,
            train_dump,
            grad_norms={"actor": 0.8, "critic": 0.4},
            checkpoint_files=["latest_checkpointed_iteration.txt"],
            deterministic_sampling=True,
        )
        self.assertTrue(report["passed"], report["failed_checks"])
        check = next(
            check
            for check in report["checks"]
            if check["name"] == "deterministic_request_sampling_seed_contract"
        )
        self.assertEqual(check["detail"]["request_seed_records"], 3)

        rollout_dump["samples"][1]["metadata"]["compactionrl_sampling_seeds"][0][
            "seed"
        ] += 1
        broken = audit_payloads(
            rollout_dump,
            train_dump,
            grad_norms={"actor": 0.8, "critic": 0.4},
            checkpoint_files=["latest_checkpointed_iteration.txt"],
            deterministic_sampling=True,
        )
        self.assertFalse(broken["passed"])
        self.assertIn(
            "deterministic_request_sampling_seed_contract", broken["failed_checks"]
        )

    def test_critic_update_metrics_count_sequential_updates(self) -> None:
        log = "\n".join(
            [
                "critic-step 0: {'train/critic-value_loss': 6.4, 'train/critic-grad_norm': 1200.0}",
                "critic-step 0: {'train/critic-value_loss': 5.7, 'train/critic-grad_norm': 1098.9}",
            ]
        )
        self.assertEqual(
            critic_update_metrics(log),
            [
                {"value_loss": 6.4, "grad_norm": 1200.0},
                {"value_loss": 5.7, "grad_norm": 1098.9},
            ],
        )

    def test_deterministic_training_marker_count_covers_both_roles(self) -> None:
        log = "\n".join(
            [
                "actor rank 0 > running in deterministic mode",
                "critic rank 0 > running in deterministic mode",
            ]
        )
        self.assertEqual(deterministic_training_marker_count(log), 2)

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

    def test_summary_only_kl_mask_and_original_denominator_are_audited(self) -> None:
        rollout_dump, train_dump = fixture_payloads()
        rollout_data = train_dump["rollout_data"]
        rollout_data["compactionrl_kl_loss_masks"] = [
            [0, 0, 0],
            [1, 1],
            [0, 0, 0],
        ]
        rollout_data["rollout_mask_sums"] = [6, 6, 6]
        report = audit_payloads(
            rollout_dump,
            train_dump,
            grad_norms={"actor": 0.8, "critic": 0.4},
            checkpoint_files=["latest_checkpointed_iteration.txt"],
            summary_only_kl_loss=True,
        )
        self.assertTrue(report["passed"], report["failed_checks"])
        self.assertEqual(report["summary"]["summary_kl_tokens"], 2)
        self.assertEqual(report["summary"]["actor_kl_denominator_tokens"], 6)

        rollout_data["rollout_mask_sums"][1] = 2
        broken = audit_payloads(
            rollout_dump,
            train_dump,
            grad_norms={"actor": 0.8, "critic": 0.4},
            checkpoint_files=["latest_checkpointed_iteration.txt"],
            summary_only_kl_loss=True,
        )
        self.assertFalse(broken["passed"])
        self.assertIn(
            "summary_only_kl_keeps_original_actor_denominator",
            broken["failed_checks"],
        )

    def test_summary_auxiliary_changes_actor_advantage_but_not_returns(self) -> None:
        rollout_dump, train_dump = positive_trajectory_actor_mask_payloads()
        rollout_data = train_dump["rollout_data"]
        summary_positions = [1, 4]
        scores = [0.0, 1.0]
        offsets = [-0.5, 0.5]
        for position, score, offset in zip(summary_positions, scores, offsets):
            rollout_data["metadata"][position][
                "compactionrl_summary_fidelity_f1"
            ] = score
            rollout_data["advantages"][position] = [
                advantage + offset
                for advantage in rollout_data["advantages"][position]
            ]
        rollout_data["compactionrl_summary_auxiliary_offsets"] = [
            0.0,
            offsets[0],
            0.0,
            0.0,
            offsets[1],
            0.0,
        ]
        rollout_data["compactionrl_summary_auxiliary_token_count"] = 4
        original_returns = copy.deepcopy(rollout_data["returns"])

        report = audit_payloads(
            rollout_dump,
            train_dump,
            grad_norms={"actor": 0.8, "critic": 0.4},
            checkpoint_files=["latest_checkpointed_iteration.txt"],
            actor_positive_reward_advantages_only=True,
            actor_reward_threshold=0.0,
            summary_fidelity_auxiliary_coefficient=0.5,
        )

        self.assertTrue(report["passed"], report["failed_checks"])
        self.assertEqual(rollout_data["returns"], original_returns)
        self.assertLess(report["summary"]["max_return_error"], 1e-12)
        self.assertEqual(report["summary"]["summary_auxiliary_token_count"], 4)
        check = next(
            check
            for check in report["checks"]
            if check["name"] == "actor_summary_auxiliary_leave_one_out_parity"
        )
        self.assertTrue(check["passed"])

    def test_summary_token_credit_changes_only_local_actor_advantages(self) -> None:
        rollout_dump, train_dump = positive_trajectory_actor_mask_payloads()
        rollout_data = train_dump["rollout_data"]
        coefficient = 0.25
        summary_positions = [1, 4]
        raw_credit = [[1.0, -1.0], [0.5, -0.5]]
        saved_offsets = [[0.0] * len(row) for row in rollout_data["advantages"]]
        for position, credit in zip(summary_positions, raw_credit):
            rollout_data["metadata"][position][
                "compactionrl_summary_token_credit"
            ] = credit
            offsets = [coefficient * value for value in credit]
            saved_offsets[position] = offsets
            rollout_data["advantages"][position] = [
                advantage + offset
                for advantage, offset in zip(
                    rollout_data["advantages"][position],
                    offsets,
                )
            ]
        rollout_data["compactionrl_summary_token_credit_offsets"] = saved_offsets
        rollout_data["compactionrl_summary_token_credit_positive_tokens"] = 2
        rollout_data["compactionrl_summary_token_credit_negative_tokens"] = 2
        rollout_data["compactionrl_summary_token_credit_absolute_mass"] = 0.75
        original_returns = copy.deepcopy(rollout_data["returns"])

        report = audit_payloads(
            rollout_dump,
            train_dump,
            grad_norms={"actor": 0.8, "critic": 0.4},
            checkpoint_files=[
                "checkpoints/latest_checkpointed_iteration.txt",
                "checkpoints/critic/latest_checkpointed_iteration.txt",
            ],
            actor_positive_reward_advantages_only=True,
            actor_reward_threshold=0.0,
            summary_token_credit_coefficient=coefficient,
        )

        self.assertTrue(report["passed"], report["failed_checks"])
        self.assertEqual(rollout_data["returns"], original_returns)
        self.assertLess(report["summary"]["max_return_error"], 1e-12)
        self.assertEqual(
            report["summary"]["summary_token_credit_positive_tokens"],
            2,
        )
        self.assertEqual(
            report["summary"]["summary_token_credit_negative_tokens"],
            2,
        )
        check = next(
            check
            for check in report["checks"]
            if check["name"] == "actor_summary_token_credit_parity"
        )
        self.assertTrue(check["passed"])

        missing_critic_tracker = audit_payloads(
            rollout_dump,
            train_dump,
            grad_norms={"actor": 0.8, "critic": 0.4},
            checkpoint_files=["checkpoints/latest_checkpointed_iteration.txt"],
            actor_positive_reward_advantages_only=True,
            actor_reward_threshold=0.0,
            summary_token_credit_coefficient=coefficient,
        )
        self.assertFalse(missing_critic_tracker["passed"])
        self.assertIn(
            "actor_and_critic_checkpoint_trackers_present",
            missing_critic_tracker["failed_checks"],
        )

    def test_expected_actor_skip_requires_zero_positive_reward_and_no_grad(self) -> None:
        rollout_dump, train_dump = zero_reward_payloads()
        report = audit_payloads(
            rollout_dump,
            train_dump,
            grad_norms={"grad_norm_critic_0_0.pt": 0.4},
            checkpoint_files=[
                "checkpoints/latest_checkpointed_iteration.txt",
                "checkpoints/critic/latest_checkpointed_iteration.txt",
            ],
            expect_actor_skipped=True,
        )
        self.assertTrue(report["passed"], report["failed_checks"])
        self.assertIn(
            "actor_optimizer_skipped_zero_positive_reward_batch",
            {check["name"] for check in report["checks"] if check["passed"]},
        )

        leaked_actor_update = audit_payloads(
            rollout_dump,
            train_dump,
            grad_norms={"actor": 0.2, "critic": 0.4},
            checkpoint_files=["latest_checkpointed_iteration.txt"],
            expect_actor_skipped=True,
        )
        self.assertFalse(leaked_actor_update["passed"])
        self.assertIn(
            "actor_optimizer_skipped_zero_positive_reward_batch",
            leaked_actor_update["failed_checks"],
        )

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

    def test_positive_trajectory_actor_mask_preserves_gae_and_returns(self) -> None:
        rollout_dump, train_dump = positive_trajectory_actor_mask_payloads()
        report = audit_payloads(
            rollout_dump,
            train_dump,
            grad_norms={"actor": 0.8, "critic": 0.4},
            checkpoint_files=["latest_checkpointed_iteration.txt"],
            actor_positive_reward_advantages_only=True,
        )
        self.assertTrue(report["passed"], report["failed_checks"])
        self.assertEqual(
            report["summary"]["actor_advantage_masked_logical_rollouts"], 1
        )
        self.assertEqual(
            report["summary"]["actor_advantage_enabled_logical_rollouts"], 1
        )
        self.assertIn(
            "zero_reward_actor_advantages_masked_after_gae",
            {check["name"] for check in report["checks"] if check["passed"]},
        )
        self.assertIn(
            "nonpositive_reward_actor_advantages_masked_after_gae",
            {check["name"] for check in report["checks"] if check["passed"]},
        )

    def test_positive_trajectory_actor_mask_detects_leaked_advantage(self) -> None:
        rollout_dump, train_dump = positive_trajectory_actor_mask_payloads()
        train_dump["rollout_data"]["advantages"][0][0] = 0.1
        report = audit_payloads(
            rollout_dump,
            train_dump,
            grad_norms={"actor": 0.8, "critic": 0.4},
            checkpoint_files=["latest_checkpointed_iteration.txt"],
            actor_positive_reward_advantages_only=True,
        )
        self.assertFalse(report["passed"])
        self.assertIn(
            "cross_trajectory_gae_numerical_parity", report["failed_checks"]
        )

    def test_actor_reward_threshold_is_audited(self) -> None:
        rollout_dump, train_dump = positive_trajectory_actor_mask_payloads()
        report = audit_payloads(
            rollout_dump,
            train_dump,
            grad_norms={"actor": 0.8, "critic": 0.4},
            checkpoint_files=["latest_checkpointed_iteration.txt"],
            actor_positive_reward_advantages_only=True,
            actor_reward_threshold=0.5,
        )
        self.assertTrue(report["passed"], report["failed_checks"])
        self.assertEqual(report["actor_reward_threshold"], 0.5)
        self.assertIn(
            "below_threshold_actor_advantages_masked_after_gae",
            {check["name"] for check in report["checks"] if check["passed"]},
        )

    def test_positive_trajectory_actor_mask_detects_raw_reward_reordering(self) -> None:
        rollout_dump, train_dump = positive_trajectory_actor_mask_payloads()
        # Move the only positive raw reward from the saved positive logical
        # rollout into the saved zero-reward rollout. This is the failure mode
        # produced when upstream partitions rollout_ids but not raw_reward.
        train_dump["rollout_data"]["raw_reward"] = [
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
        ]
        report = audit_payloads(
            rollout_dump,
            train_dump,
            grad_norms={"actor": 0.8, "critic": 0.4},
            checkpoint_files=["latest_checkpointed_iteration.txt"],
            actor_positive_reward_advantages_only=True,
        )
        self.assertFalse(report["passed"])
        self.assertIn(
            "raw_reward_aligned_with_saved_logical_trajectory",
            report["failed_checks"],
        )

    def test_summary_loss_masked_arm_keeps_summary_value_target(self) -> None:
        rollout_dump, train_dump = fixture_payloads()
        rollout_dump["samples"][1]["loss_mask"] = [0, 0]
        rollout_dump["samples"][2]["metadata"]["compactionrl_prior_summary_sampled"] = True
        rollout_data = train_dump["rollout_data"]
        rollout_data["loss_masks"][1] = [0, 0]
        report = audit_payloads(
            rollout_dump,
            train_dump,
            grad_norms={"actor": 0.8, "critic": 0.4},
            checkpoint_files=["latest_checkpointed_iteration.txt"],
            train_summaries=False,
        )
        self.assertTrue(report["passed"], report["failed_checks"])
        names = {check["name"] for check in report["checks"] if check["passed"]}
        self.assertIn("summary_sampled_but_excluded_from_actor_loss", names)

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

    def test_stitched_bootstrap_artifact_parity(self) -> None:
        rollout_dump, train_dump = fixture_payloads()
        rollout_data = train_dump["rollout_data"]
        signals = []
        for position, (kind, mask, values) in enumerate(
            zip(
                ("execution", "summary", "execution"),
                rollout_data["loss_masks"],
                rollout_data["values"],
            )
        ):
            optimized_values = tuple(
                value for value, enabled in zip(values, mask) if enabled
            )
            reward = 1.0 if position == 2 else 0.0
            signals.append(
                SegmentSignals(
                    terminal_reward_vector(len(optimized_values), reward),
                    optimized_values,
                    kind,
                )
            )
        estimates = stitched_trajectory_gae(signals, gamma=1.0, alpha=1.5)
        for position, (mask, estimate) in enumerate(
            zip(rollout_data["loss_masks"], estimates)
        ):
            advantage_iter = iter(estimate.advantages)
            return_iter = iter(estimate.returns)
            rollout_data["advantages"][position] = [
                next(advantage_iter) if enabled else 0.0 for enabled in mask
            ]
            rollout_data["returns"][position] = [
                next(return_iter) if enabled else 0.0 for enabled in mask
            ]
        report = audit_payloads(
            rollout_dump,
            train_dump,
            grad_norms={"actor": 0.8, "critic": 0.4},
            checkpoint_files=["latest_checkpointed_iteration.txt"],
            value_target_mode="stitched_bootstrap",
            correction_mode="tokenwise_lambda",
        )
        self.assertTrue(report["passed"], report["failed_checks"])
        self.assertEqual(report["value_target_mode"], "stitched_bootstrap")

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
