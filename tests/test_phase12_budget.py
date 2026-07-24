import json
import unittest
from copy import deepcopy
from pathlib import Path

from compactionrl.phase12_budget import (
    validate_phase12_evaluation_budget,
    validate_phase12_training_budget,
)


ROOT = Path(__file__).resolve().parents[1]


def protocol() -> dict:
    return json.loads(
        (ROOT / "configs" / "phase12_kl_strength_pilot.json").read_text()
    )


def training_settings(**overrides) -> dict:
    settings = {
        "seed": 223,
        "rollout_seed": 227,
        "num_rollout": 39,
        "critic_only_steps": 12,
        "rollout_batch_size": 48,
        "max_run_seconds": 780,
        "actor_lr": 1.0e-6,
        "critic_lr": 3.0e-6,
        "kl_loss_coef": 0.03,
        "kl_loss_type": "k3",
        "max_tokens_per_gpu": 2048,
        "resume_run_dir": (
            "/results/runs/"
            "20260722T005856Z_fb0d3c3a2b84_full_planphase11summarykl_s223"
        ),
    }
    settings.update(overrides)
    return settings


def training_protocol() -> dict:
    frozen = deepcopy(protocol())
    frozen["cost_gate"]["modal_training_authorized"] = True
    frozen["cost_gate"]["modal_evaluation_authorized"] = False
    frozen["cost_gate"]["training_attempt_history"] = frozen["cost_gate"][
        "training_attempt_history"
    ][:1]
    return frozen


def evaluation_settings(**overrides) -> dict:
    settings = {
        "checkpoint_run_dir": (
            "/results/runs/"
            "20260724T023947Z_322c75cac4c0_full_planphase12summarykl003_s223"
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
    settings.update(overrides)
    return settings


def evaluation_protocol() -> dict:
    frozen = deepcopy(protocol())
    frozen["cost_gate"]["modal_evaluation_authorized"] = True
    frozen["cost_gate"]["evaluation_attempt_history"] = []
    return frozen


class Phase12BudgetTest(unittest.TestCase):
    def test_accepts_only_frozen_three_update_training(self) -> None:
        validate_phase12_training_budget(
            training_protocol(), **training_settings()
        )
        with self.assertRaisesRegex(ValueError, "num_rollout"):
            validate_phase12_training_budget(
                training_protocol(), **training_settings(num_rollout=40)
            )
        with self.assertRaisesRegex(ValueError, "kl_loss_coef"):
            validate_phase12_training_budget(
                training_protocol(), **training_settings(kl_loss_coef=0.01)
            )
        with self.assertRaisesRegex(ValueError, "max_run_seconds"):
            validate_phase12_training_budget(
                training_protocol(), **training_settings(max_run_seconds=781)
            )

    def test_evaluation_is_closed_before_training_gate(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "on hold"):
            validate_phase12_evaluation_budget(
                protocol(), **evaluation_settings()
            )

    def test_accepts_only_exact_authorized_evaluation(self) -> None:
        validate_phase12_evaluation_budget(
            evaluation_protocol(), **evaluation_settings()
        )
        with self.assertRaisesRegex(ValueError, "num_tasks"):
            validate_phase12_evaluation_budget(
                evaluation_protocol(), **evaluation_settings(num_tasks=59)
            )
        with self.assertRaisesRegex(ValueError, "max_eval_seconds"):
            validate_phase12_evaluation_budget(
                evaluation_protocol(), **evaluation_settings(max_eval_seconds=451)
            )


if __name__ == "__main__":
    unittest.main()
