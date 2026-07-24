import json
import unittest
from copy import deepcopy
from pathlib import Path

from compactionrl.phase13_budget import (
    validate_phase13_evaluation_budget,
    validate_phase13_training_budget,
)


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
    frozen["cost_gate"]["training_attempt_history"] = frozen["cost_gate"][
        "training_attempt_history"
    ][:1]
    return frozen


def evaluation_settings(**overrides) -> dict:
    values = {
        "checkpoint_run_dir": (
            "/results/runs/"
            "20260724T054018Z_4dfb5736ad76_full_planphase13summaryaux_s223"
        ),
        "checkpoint_iteration": 38,
        "arm": "full",
        "split": "dev",
        "num_tasks": 60,
        "deterministic_rollout": True,
        "rollout_seed": 42,
        "full_context": False,
        "plan_schema_hint": False,
        "plan_example_hint": True,
        "task_type": "ordered_plan",
        "dataset_name": "synthetic_phase10",
        "max_eval_seconds": 450,
    }
    values.update(overrides)
    return values


def authorized_evaluation_protocol() -> dict:
    frozen = deepcopy(protocol())
    frozen["cost_gate"]["modal_evaluation_authorized"] = True
    frozen["cost_gate"]["evaluation_attempt_history"] = []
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

    def test_accepts_only_exact_frozen_dev_evaluation(self) -> None:
        validate_phase13_evaluation_budget(
            authorized_evaluation_protocol(), **evaluation_settings()
        )
        with self.assertRaisesRegex(ValueError, "num_tasks"):
            validate_phase13_evaluation_budget(
                authorized_evaluation_protocol(),
                **evaluation_settings(num_tasks=59),
            )
        with self.assertRaisesRegex(ValueError, "max_eval_seconds"):
            validate_phase13_evaluation_budget(
                authorized_evaluation_protocol(),
                **evaluation_settings(max_eval_seconds=451),
            )

    def test_completed_evaluation_is_closed(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "on hold"):
            validate_phase13_evaluation_budget(
                protocol(), **evaluation_settings()
            )


if __name__ == "__main__":
    unittest.main()
