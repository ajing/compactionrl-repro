from __future__ import annotations

from types import SimpleNamespace
import unittest

from compactionrl.adapters.slime import (
    _length_adaptive_lambda,
    _ordered_group_indices,
    _group_segment_kinds,
    _positive_reward_group_flags,
    _tokenwise_correction_factors,
    build_summary_fidelity_auxiliary_offsets,
    build_summary_only_kl_masks,
    build_summary_token_credit_offsets,
    compactionrl_advantages,
    sync_override_scheduler_param_groups,
)


class SlimeAdapterTests(unittest.TestCase):
    def test_module_import_does_not_require_torch(self) -> None:
        self.assertTrue(callable(compactionrl_advantages))

    def test_adapter_lambda_matches_core_rule(self) -> None:
        self.assertAlmostEqual(_length_adaptive_lambda(10, 1.5), 1.0 - 1.0 / 15.0)

    def test_dynamic_pack_order_is_restored_from_sample_indices(self) -> None:
        rollout_ids = [10, 11, 10, 11, 10]
        sample_indices = [1002, 1101, 1000, 1100, 1001]
        self.assertEqual(
            _ordered_group_indices(rollout_ids, sample_indices),
            [[2, 4, 0], [3, 1]],
        )

    def test_duplicate_segment_order_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _ordered_group_indices([10, 10], [1000, 1000])

    def test_segment_kind_is_recovered_after_dynamic_reordering(self) -> None:
        indices = [2, 0, 1]
        sample_indices = [7002, 7000, 7001]
        self.assertEqual(
            _group_segment_kinds(indices, sample_indices),
            ["summary", "execution", "execution"],
        )

    def test_summary_only_kl_mask_survives_dynamic_reordering(self) -> None:
        self.assertEqual(
            build_summary_only_kl_masks(
                [[1, 1], [1, 0, 1], [0, 1]],
                [7002, 7001, 7000],
            ),
            [[0, 0], [1, 0, 1], [0, 0]],
        )

    def test_summary_only_kl_preserves_original_actor_mask(self) -> None:
        masks = [[1, 0, 1], [0, 1, 1]]
        output = build_summary_only_kl_masks(masks, [2000, 2001])
        self.assertEqual(output, [[0, 0, 0], [0, 1, 1]])
        self.assertEqual(masks, [[1, 0, 1], [0, 1, 1]])
        # The KL numerator retains two tokens, while slime's denominator stays
        # the original four actor tokens.  The helper never renormalizes it.
        self.assertEqual(sum(map(sum, output)), 2)
        self.assertEqual(sum(map(sum, masks)), 4)

    def test_summary_only_kl_requires_alignment_and_binary_masks(self) -> None:
        with self.assertRaisesRegex(ValueError, "misaligned"):
            build_summary_only_kl_masks([[1]], [0, 1])
        with self.assertRaisesRegex(ValueError, "binary"):
            build_summary_only_kl_masks([[1, 2]], [1])
        with self.assertRaisesRegex(KeyError, "sample_indices"):
            build_summary_only_kl_masks([[1]], None)

    def test_summary_auxiliary_uses_same_order_leave_one_out_baseline(self) -> None:
        offsets = build_summary_fidelity_auxiliary_offsets(
            [
                {},
                {"compactionrl_summary_fidelity_f1": 1.0},
                {},
                {"compactionrl_summary_fidelity_f1": 0.4},
                {},
                {"compactionrl_summary_fidelity_f1": 0.7},
            ],
            [1000, 1001, 1002, 2001, 2002, 3001],
            coefficient=0.5,
        )
        self.assertEqual(offsets[0], 0.0)
        self.assertAlmostEqual(offsets[1], 0.5 * (1.0 - 0.55))
        self.assertEqual(offsets[2], 0.0)
        self.assertAlmostEqual(offsets[3], 0.5 * (0.4 - 0.85))
        self.assertEqual(offsets[4], 0.0)
        self.assertAlmostEqual(offsets[5], 0.5 * (0.7 - 0.7))
        self.assertAlmostEqual(sum(offsets), 0.0)

    def test_summary_auxiliary_centers_each_compaction_order_separately(self) -> None:
        offsets = build_summary_fidelity_auxiliary_offsets(
            [
                {"compactionrl_summary_fidelity_f1": 1.0},
                {"compactionrl_summary_fidelity_f1": 0.2},
                {"compactionrl_summary_fidelity_f1": 0.5},
            ],
            [1001, 1003, 2001],
            coefficient=1.0,
        )
        self.assertEqual(offsets, [0.5, 0.0, -0.5])

    def test_summary_auxiliary_rejects_missing_or_invalid_scores(self) -> None:
        with self.assertRaisesRegex(KeyError, "metadata"):
            build_summary_fidelity_auxiliary_offsets(None, [1], coefficient=1.0)
        with self.assertRaisesRegex(KeyError, "fidelity"):
            build_summary_fidelity_auxiliary_offsets([{}], [1], coefficient=1.0)
        with self.assertRaisesRegex(ValueError, r"in \[0, 1\]"):
            build_summary_fidelity_auxiliary_offsets(
                [{"compactionrl_summary_fidelity_f1": 1.1}],
                [1],
                coefficient=1.0,
            )
        with self.assertRaisesRegex(ValueError, "coefficient"):
            build_summary_fidelity_auxiliary_offsets(
                [{"compactionrl_summary_fidelity_f1": 1.0}],
                [1],
                coefficient=-1.0,
            )

    def test_summary_token_credit_is_local_scaled_and_summary_only(self) -> None:
        offsets = build_summary_token_credit_offsets(
            [
                {},
                {"compactionrl_summary_token_credit": [0.5, 0.5, -1.0, 0.0]},
            ],
            [1000, 1001],
            [[1, 1], [1, 1, 1, 1]],
            coefficient=0.25,
        )
        self.assertEqual(offsets[0], [0.0, 0.0])
        self.assertEqual(offsets[1], [0.125, 0.125, -0.25, 0.0])
        self.assertEqual(sum(offsets[1]), 0.0)

    def test_summary_token_credit_rejects_bad_alignment_and_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "misaligned"):
            build_summary_token_credit_offsets(
                [{"compactionrl_summary_token_credit": [1.0]}],
                [1],
                [[1, 1]],
                coefficient=0.25,
            )
        with self.assertRaisesRegex(ValueError, r"in \[-1, 1\]"):
            build_summary_token_credit_offsets(
                [{"compactionrl_summary_token_credit": [2.0]}],
                [1],
                [[1]],
                coefficient=0.25,
            )

    def test_tokenwise_correction_matches_mixed_lambda_reference(self) -> None:
        corrections = _tokenwise_correction_factors(
            [2, 1, 2], [0.5, 0.8, 0.9], gamma=1.0
        )
        self.assertAlmostEqual(corrections[0], 0.5 * 0.8 * 0.9)
        self.assertAlmostEqual(corrections[1], 0.8 * 0.9)
        self.assertEqual(corrections[2], 1.0)

    def test_positive_reward_flags_are_logical_trajectory_aligned(self) -> None:
        flags = _positive_reward_group_flags(
            [[2, 0], [1]],
            [0.0, 1.0, 0.0],
        )
        self.assertEqual(flags, [False, True])

    def test_positive_reward_flags_aggregate_sparse_terminal_reward(self) -> None:
        self.assertEqual(
            _positive_reward_group_flags(
                [[0, 1, 2], [3, 4, 5]],
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            ),
            [True, False],
        )

    def test_positive_reward_flags_disable_negative_dense_returns(self) -> None:
        self.assertEqual(
            _positive_reward_group_flags(
                [[0, 1], [2, 3], [4, 5]],
                [0.0, -0.75, 0.0, 0.0, 0.0, 0.25],
            ),
            [False, False, True],
        )

    def test_reward_threshold_selects_only_high_fidelity_successes(self) -> None:
        self.assertEqual(
            _positive_reward_group_flags(
                [[0], [1], [2]],
                [0.75, 0.95, 1.0],
                threshold=0.9,
            ),
            [False, True, True],
        )

    def test_reward_threshold_must_be_finite(self) -> None:
        with self.assertRaisesRegex(ValueError, "threshold must be finite"):
            _positive_reward_group_flags([[0]], [1.0], threshold=float("nan"))

    def test_positive_reward_flags_require_raw_rewards(self) -> None:
        with self.assertRaisesRegex(KeyError, "raw_reward"):
            _positive_reward_group_flags([[0]], None)

    def test_resume_scheduler_hook_replaces_checkpoint_default_lr_once(self) -> None:
        class Optimizer:
            def __init__(self):
                self.param_groups = [
                    {
                        "default_config": True,
                        "max_lr": 3e-6,
                        "min_lr": 0.0,
                        "lr": 3e-6,
                    },
                    {
                        "default_config": False,
                        "max_lr": 9e-6,
                        "min_lr": 0.0,
                        "lr": 9e-6,
                    },
                ]

        class Scheduler:
            def __init__(self, optimizer):
                self.optimizer = optimizer
                self.increments = []

            def step(self, increment):
                self.increments.append(increment)
                for group in self.optimizer.param_groups:
                    group["lr"] = group["max_lr"]

        optimizer = Optimizer()
        scheduler = Scheduler(optimizer)
        args = SimpleNamespace(
            override_opt_param_scheduler=True,
            lr=1e-6,
            min_lr=0.0,
        )
        hook_args = (args, 52, 0, [], optimizer, scheduler)

        sync_override_scheduler_param_groups(*hook_args)
        sync_override_scheduler_param_groups(*hook_args)

        self.assertEqual(optimizer.param_groups[0]["max_lr"], 1e-6)
        self.assertEqual(optimizer.param_groups[0]["lr"], 1e-6)
        self.assertEqual(optimizer.param_groups[1]["max_lr"], 9e-6)
        self.assertEqual(scheduler.increments, [0])

    def test_scheduler_hook_is_noop_without_override(self) -> None:
        optimizer = SimpleNamespace(param_groups=[{"max_lr": 3e-6}])
        scheduler = SimpleNamespace(step=lambda increment: self.fail("unexpected step"))
        args = SimpleNamespace(override_opt_param_scheduler=False, lr=1e-6)

        sync_override_scheduler_param_groups(args, 0, 0, [], optimizer, scheduler)

        self.assertEqual(optimizer.param_groups[0]["max_lr"], 3e-6)


if __name__ == "__main__":
    unittest.main()
