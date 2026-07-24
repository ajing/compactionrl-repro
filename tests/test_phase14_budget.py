import json
import unittest
from copy import deepcopy
from pathlib import Path

from compactionrl.phase14_budget import validate_phase14_training_budget


ROOT = Path(__file__).resolve().parents[1]


def protocol() -> dict:
    return json.loads(
        (ROOT / "configs" / "phase14_token_credit.json").read_text()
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


class Phase14BudgetTest(unittest.TestCase):
    def test_accepts_authorized_repair_retry(self) -> None:
        retry = deepcopy(protocol())
        retry["cost_gate"]["modal_training_authorized"] = True
        retry["cost_gate"]["training_attempt_history"] = retry["cost_gate"][
            "training_attempt_history"
        ][:1]
        validate_phase14_training_budget(retry, **settings())

    def test_accepts_only_exact_single_update_probe(self) -> None:
        validate_phase14_training_budget(authorized_protocol(), **settings())
        with self.assertRaisesRegex(ValueError, "num_rollout"):
            validate_phase14_training_budget(
                authorized_protocol(),
                **settings(num_rollout=38),
            )
        with self.assertRaisesRegex(ValueError, "kl_loss_coef"):
            validate_phase14_training_budget(
                authorized_protocol(),
                **settings(kl_loss_coef=0.01),
            )
        with self.assertRaisesRegex(ValueError, "deterministic_training"):
            validate_phase14_training_budget(
                authorized_protocol(),
                **settings(deterministic_training=False),
            )

    def test_hold_and_consumed_attempt_fail_before_allocation(self) -> None:
        held = deepcopy(protocol())
        held["cost_gate"]["modal_training_authorized"] = False
        with self.assertRaisesRegex(RuntimeError, "on hold"):
            validate_phase14_training_budget(held, **settings())
        frozen = authorized_protocol()
        frozen["cost_gate"]["training_attempt_history"] = [{"attempt": 1}]
        with self.assertRaisesRegex(RuntimeError, "pre-optimizer"):
            validate_phase14_training_budget(frozen, **settings())
        frozen["cost_gate"]["training_attempt_history"] = [
            {
                "attempt": 1,
                "returncode": 1,
                "failure_stage": "rollout_generation_before_optimizer",
                "checkpoint_written": False,
            },
            {
                "attempt": 2,
                "returncode": 1,
                "failure_stage": "rollout_generation_before_optimizer",
                "checkpoint_written": False,
            },
        ]
        with self.assertRaisesRegex(RuntimeError, "no attempt"):
            validate_phase14_training_budget(frozen, **settings())


if __name__ == "__main__":
    unittest.main()
