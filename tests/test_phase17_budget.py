import json
import unittest
from copy import deepcopy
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
        held = deepcopy(self.protocol)
        held["cost_gate"]["modal_training_authorized"] = False
        with self.assertRaisesRegex(RuntimeError, "on hold"):
            validate_phase17_training_budget(held)

    def test_evaluation_is_fail_closed(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "on hold"):
            validate_phase17_evaluation_budget(self.protocol)

    def test_training_accepts_only_the_frozen_second_attempt(self) -> None:
        authorized = deepcopy(self.protocol)
        authorized["cost_gate"]["modal_training_authorized"] = True
        authorized["cost_gate"]["training_attempt_history"] = authorized[
            "cost_gate"
        ]["training_attempt_history"][:1]
        settings = dict(authorized["frozen_training_settings"])
        validate_phase17_training_budget(authorized, **settings)
        with self.assertRaisesRegex(ValueError, "rollout_batch_size"):
            validate_phase17_training_budget(
                authorized,
                **{**settings, "rollout_batch_size": 47},
            )
        with self.assertRaisesRegex(ValueError, "training_dataset"):
            validate_phase17_training_budget(
                authorized,
                **{**settings, "training_dataset": "synthetic"},
            )
        consumed = deepcopy(authorized)
        consumed["cost_gate"]["training_attempt_history"].append(
            {
                "attempt": 2,
                "function_elapsed_gpu_minutes_upper_bound": 32,
            }
        )
        with self.assertRaisesRegex(RuntimeError, "no attempt"):
            validate_phase17_training_budget(consumed, **settings)

    def test_training_enforces_the_cumulative_cap(self) -> None:
        authorized = deepcopy(self.protocol)
        authorized["cost_gate"]["modal_training_authorized"] = True
        authorized["cost_gate"]["training_attempt_history"] = authorized[
            "cost_gate"
        ]["training_attempt_history"][:1]
        authorized["cost_gate"]["maximum_cumulative_gpu_minutes"] = 60
        with self.assertRaisesRegex(ValueError, "cumulative"):
            validate_phase17_training_budget(
                authorized,
                **authorized["frozen_training_settings"],
            )


if __name__ == "__main__":
    unittest.main()
