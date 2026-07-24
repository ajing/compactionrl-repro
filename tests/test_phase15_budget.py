import json
import unittest
from copy import deepcopy
from pathlib import Path

from compactionrl.phase15_budget import validate_phase15_training_budget


ROOT = Path(__file__).resolve().parents[1]


def protocol() -> dict:
    return json.loads(
        (ROOT / "configs" / "phase15_token_credit_closure.json").read_text()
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


class Phase15BudgetTest(unittest.TestCase):
    def test_accepts_only_exact_single_update_closure(self) -> None:
        validate_phase15_training_budget(authorized_protocol(), **settings())
        with self.assertRaisesRegex(ValueError, "num_rollout"):
            validate_phase15_training_budget(
                authorized_protocol(), **settings(num_rollout=38)
            )
        with self.assertRaisesRegex(ValueError, "deterministic_training"):
            validate_phase15_training_budget(
                authorized_protocol(), **settings(deterministic_training=False)
            )

    def test_hold_and_consumed_attempt_fail_before_allocation(self) -> None:
        held = deepcopy(protocol())
        held["cost_gate"]["modal_training_authorized"] = False
        with self.assertRaisesRegex(RuntimeError, "on hold"):
            validate_phase15_training_budget(held, **settings())
        consumed = authorized_protocol()
        consumed["cost_gate"]["training_attempt_history"] = [{"attempt": 1}]
        with self.assertRaisesRegex(RuntimeError, "no attempt"):
            validate_phase15_training_budget(consumed, **settings())

    def test_attempt_count_and_gpu_cap_are_frozen(self) -> None:
        invalid = authorized_protocol()
        invalid["cost_gate"]["maximum_attempts"] = 2
        with self.assertRaisesRegex(ValueError, "exactly one"):
            validate_phase15_training_budget(invalid, **settings())
        invalid = authorized_protocol()
        invalid["cost_gate"]["maximum_gpu_minutes"] = 27
        with self.assertRaisesRegex(ValueError, "GPU-minute"):
            validate_phase15_training_budget(invalid, **settings())


if __name__ == "__main__":
    unittest.main()
