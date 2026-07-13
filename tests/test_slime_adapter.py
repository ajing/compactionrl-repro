from __future__ import annotations

import unittest

from compactionrl.adapters.slime import _length_adaptive_lambda, compactionrl_advantages


class SlimeAdapterTests(unittest.TestCase):
    def test_module_import_does_not_require_torch(self) -> None:
        self.assertTrue(callable(compactionrl_advantages))

    def test_adapter_lambda_matches_core_rule(self) -> None:
        self.assertAlmostEqual(_length_adaptive_lambda(10, 1.5), 1.0 - 1.0 / 15.0)


if __name__ == "__main__":
    unittest.main()
