from __future__ import annotations

import unittest

from compactionrl.adapters.slime import (
    _length_adaptive_lambda,
    _ordered_group_indices,
    _group_segment_kinds,
    _tokenwise_correction_factors,
    compactionrl_advantages,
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

    def test_tokenwise_correction_matches_mixed_lambda_reference(self) -> None:
        corrections = _tokenwise_correction_factors(
            [2, 1, 2], [0.5, 0.8, 0.9], gamma=1.0
        )
        self.assertAlmostEqual(corrections[0], 0.5 * 0.8 * 0.9)
        self.assertAlmostEqual(corrections[1], 0.8 * 0.9)
        self.assertEqual(corrections[2], 1.0)


if __name__ == "__main__":
    unittest.main()
