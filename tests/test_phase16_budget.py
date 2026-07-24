import json
import unittest
from copy import deepcopy
from pathlib import Path

from compactionrl.phase16_budget import (
    validate_phase16_evaluation_budget,
    validate_phase16_training_budget,
)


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

    def test_actor_only_diagnostic_is_exact_and_single_attempt(self) -> None:
        frozen = deepcopy(protocol())
        frozen["cost_gate"]["modal_evaluation_authorized"] = True
        frozen["cost_gate"]["evaluation_attempt_history"] = []
        evaluation = dict(frozen["frozen_diagnostic_settings"])
        validate_phase16_evaluation_budget(frozen, **evaluation)
        with self.assertRaisesRegex(ValueError, "num_tasks"):
            validate_phase16_evaluation_budget(
                frozen, **{**evaluation, "num_tasks": 59}
            )
        consumed = deepcopy(frozen)
        consumed["cost_gate"]["evaluation_attempt_history"] = [{"attempt": 1}]
        with self.assertRaisesRegex(RuntimeError, "no attempt"):
            validate_phase16_evaluation_budget(consumed, **evaluation)

    def test_diagnostic_requires_passing_mechanism_and_actor_checkpoint(self) -> None:
        frozen = deepcopy(protocol())
        frozen["cost_gate"]["modal_evaluation_authorized"] = True
        frozen["cost_gate"]["evaluation_attempt_history"] = []
        evaluation = dict(frozen["frozen_diagnostic_settings"])
        validate_phase16_evaluation_budget(frozen, **evaluation)
        broken = deepcopy(frozen)
        broken["live_result"]["mechanism_status"] = "failed"
        with self.assertRaisesRegex(RuntimeError, "mechanism"):
            validate_phase16_evaluation_budget(broken, **evaluation)
        broken = deepcopy(frozen)
        broken["live_result"]["actor_checkpoint_complete"] = False
        with self.assertRaisesRegex(RuntimeError, "actor checkpoint"):
            validate_phase16_evaluation_budget(broken, **evaluation)


if __name__ == "__main__":
    unittest.main()
