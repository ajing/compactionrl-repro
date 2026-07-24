import json
import unittest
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
        "max_run_seconds": 420,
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


class Phase12BudgetTest(unittest.TestCase):
    def test_accepts_only_frozen_three_update_training(self) -> None:
        validate_phase12_training_budget(protocol(), **training_settings())
        with self.assertRaisesRegex(ValueError, "num_rollout"):
            validate_phase12_training_budget(
                protocol(), **training_settings(num_rollout=40)
            )
        with self.assertRaisesRegex(ValueError, "kl_loss_coef"):
            validate_phase12_training_budget(
                protocol(), **training_settings(kl_loss_coef=0.01)
            )
        with self.assertRaisesRegex(ValueError, "max_run_seconds"):
            validate_phase12_training_budget(
                protocol(), **training_settings(max_run_seconds=421)
            )

    def test_evaluation_is_closed_before_training_gate(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "on hold"):
            validate_phase12_evaluation_budget(
                protocol(),
                checkpoint_run_dir="/results/runs/not-authorized",
                checkpoint_iteration=38,
                arm="full",
                split="dev",
                num_tasks=60,
                deterministic_rollout=True,
                rollout_seed=42,
                full_context=False,
                plan_schema_hint=False,
                plan_example_hint=True,
                task_type="ordered_plan",
                dataset_name="synthetic_phase10",
                max_eval_seconds=450,
            )


if __name__ == "__main__":
    unittest.main()
