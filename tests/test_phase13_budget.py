import json
import unittest
from copy import deepcopy
from pathlib import Path

from compactionrl.phase13_budget import validate_phase13_training_budget


ROOT = Path(__file__).resolve().parents[1]


def protocol() -> dict:
    return json.loads(
        (ROOT / "configs" / "phase13_summary_auxiliary.json").read_text()
    )


def settings(**overrides) -> dict:
    values = dict(protocol()["continuation_training_settings"])
    values.update(overrides)
    return values


def authorized_protocol() -> dict:
    frozen = deepcopy(protocol())
    frozen["cost_gate"]["modal_training_authorized"] = True
    return frozen


class Phase13BudgetTest(unittest.TestCase):
    def test_accepts_only_frozen_two_update_continuation(self) -> None:
        validate_phase13_training_budget(authorized_protocol(), **settings())
        with self.assertRaisesRegex(ValueError, "num_rollout"):
            validate_phase13_training_budget(
                authorized_protocol(), **settings(num_rollout=40)
            )
        with self.assertRaisesRegex(ValueError, "kl_loss_coef"):
            validate_phase13_training_budget(
                authorized_protocol(), **settings(kl_loss_coef=0.01)
            )

    def test_requires_one_passing_mechanism_probe(self) -> None:
        frozen = authorized_protocol()
        frozen["cost_gate"]["training_attempt_history"] = []
        with self.assertRaisesRegex(RuntimeError, "passing mechanism"):
            validate_phase13_training_budget(frozen, **settings())

    def test_explicit_hold_closes_before_allocation(self) -> None:
        frozen = authorized_protocol()
        frozen["cost_gate"]["modal_training_authorized"] = False
        with self.assertRaisesRegex(RuntimeError, "on hold"):
            validate_phase13_training_budget(frozen, **settings())


if __name__ == "__main__":
    unittest.main()
