import json
import unittest
from copy import deepcopy
from pathlib import Path

from compactionrl.phase15_budget import (
    validate_phase15_evaluation_budget,
    validate_phase15_training_budget,
)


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

    def test_actor_only_diagnostic_is_exact_and_single_attempt(self) -> None:
        frozen = deepcopy(protocol())
        frozen["cost_gate"]["modal_evaluation_authorized"] = True
        frozen["cost_gate"]["evaluation_attempt_history"] = []
        evaluation = dict(frozen["frozen_diagnostic_settings"])
        validate_phase15_evaluation_budget(frozen, **evaluation)
        with self.assertRaisesRegex(ValueError, "num_tasks"):
            validate_phase15_evaluation_budget(
                frozen, **{**evaluation, "num_tasks": 59}
            )
        consumed = deepcopy(frozen)
        consumed["cost_gate"]["evaluation_attempt_history"] = [{"attempt": 1}]
        with self.assertRaisesRegex(RuntimeError, "no attempt"):
            validate_phase15_evaluation_budget(consumed, **evaluation)

    def test_diagnostic_requires_mechanism_and_complete_actor_not_critic(self) -> None:
        frozen = deepcopy(protocol())
        frozen["cost_gate"]["modal_evaluation_authorized"] = True
        frozen["cost_gate"]["evaluation_attempt_history"] = []
        evaluation = dict(frozen["frozen_diagnostic_settings"])
        validate_phase15_evaluation_budget(frozen, **evaluation)
        broken = deepcopy(frozen)
        broken["live_result"]["mechanism_status"] = "failed"
        with self.assertRaisesRegex(RuntimeError, "mechanism"):
            validate_phase15_evaluation_budget(broken, **evaluation)
        broken = deepcopy(frozen)
        broken["live_result"]["actor_checkpoint_complete"] = False
        with self.assertRaisesRegex(RuntimeError, "actor checkpoint"):
            validate_phase15_evaluation_budget(broken, **evaluation)


if __name__ == "__main__":
    unittest.main()
