import json
import unittest
from copy import deepcopy
from pathlib import Path

from compactionrl.phase16_budget import validate_phase16_training_budget


ROOT = Path(__file__).resolve().parents[1]


def protocol() -> dict:
    return json.loads(
        (ROOT / "configs" / "phase16_coverage_stop_credit.json").read_text()
    )


def settings(**overrides) -> dict:
    values = dict(protocol()["frozen_training_settings"])
    values.update(overrides)
    return values


def authorized_protocol() -> dict:
    frozen = deepcopy(protocol())
    frozen["cost_gate"]["modal_training_authorized"] = True
    frozen["cost_gate"]["training_attempt_history"] = []
    return frozen


class Phase16BudgetTest(unittest.TestCase):
    def test_accepts_only_frozen_single_update(self) -> None:
        validate_phase16_training_budget(authorized_protocol(), **settings())
        with self.assertRaisesRegex(ValueError, "max_run_seconds"):
            validate_phase16_training_budget(
                authorized_protocol(), **settings(max_run_seconds=481)
            )
        with self.assertRaisesRegex(ValueError, "rollout_seed"):
            validate_phase16_training_budget(
                authorized_protocol(), **settings(rollout_seed=228)
            )

    def test_hold_and_consumed_attempt_fail(self) -> None:
        held = deepcopy(protocol())
        held["cost_gate"]["modal_training_authorized"] = False
        with self.assertRaisesRegex(RuntimeError, "on hold"):
            validate_phase16_training_budget(held, **settings())
        consumed = authorized_protocol()
        consumed["cost_gate"]["training_attempt_history"] = [{"attempt": 1}]
        with self.assertRaisesRegex(RuntimeError, "no attempt"):
            validate_phase16_training_budget(consumed, **settings())


if __name__ == "__main__":
    unittest.main()
