from __future__ import annotations

import unittest

from compactionrl.adapters.slime import (
    _length_adaptive_lambda,
    _ordered_group_indices,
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


if __name__ == "__main__":
    unittest.main()
