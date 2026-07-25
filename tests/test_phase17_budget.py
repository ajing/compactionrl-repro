import json
import unittest
from pathlib import Path

from compactionrl.phase17_budget import (
    validate_phase17_evaluation_budget,
    validate_phase17_training_budget,
)


ROOT = Path(__file__).resolve().parents[1]


class Phase17BudgetTest(unittest.TestCase):
    def setUp(self) -> None:
        self.protocol = json.loads(
            (ROOT / "configs" / "phase17_causal_prefix_credit.json").read_text()
        )

    def test_training_is_fail_closed(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "on hold"):
            validate_phase17_training_budget(self.protocol)

    def test_evaluation_is_fail_closed(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "on hold"):
            validate_phase17_evaluation_budget(self.protocol)


if __name__ == "__main__":
    unittest.main()
