from __future__ import annotations

import copy
import json
from pathlib import Path
import unittest

from compactionrl.phase11_budget import validate_phase11_training_budget


ROOT = Path(__file__).parents[1]


def protocol(
    *,
    authorized: bool,
    stage: str = "single_actor_update_preflight",
    include_history: bool = False,
) -> dict:
    payload = json.loads(
        (ROOT / "configs" / "phase11_summary_only_kl.json").read_text(
            encoding="utf-8"
        )
    )
    payload = copy.deepcopy(payload)
    payload["cost_gate"]["modal_run_authorized"] = authorized
    payload["cost_gate"]["authorized_stage"] = stage
    if include_history:
        payload["cost_gate"]["attempt_history"] = payload["cost_gate"][
            "attempt_history"
        ][:1]
    else:
        payload["cost_gate"]["attempt_history"] = []
    return payload


def settings(**overrides) -> dict:
    payload = {
        "seed": 223,
        "rollout_seed": 227,
        "num_rollout": 2,
        "critic_only_steps": 0,
        "rollout_batch_size": 48,
        "max_run_seconds": 1200,
        "actor_lr": 1e-6,
        "critic_lr": 3e-6,
        "kl_loss_coef": 0.01,
        "kl_loss_type": "k3",
        "max_tokens_per_gpu": 2048,
    }
    payload.update(overrides)
    return payload


class Phase11BudgetTests(unittest.TestCase):
    def test_hold_refuses_before_schedule_validation(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "on hold"):
            validate_phase11_training_budget(protocol(authorized=False), **settings())

    def test_exact_preflight_passes_but_full_schedule_remains_refused(self) -> None:
        validate_phase11_training_budget(protocol(authorized=True), **settings())
        with self.assertRaisesRegex(ValueError, "num_rollout"):
            validate_phase11_training_budget(
                protocol(authorized=True),
                **settings(num_rollout=36, critic_only_steps=12, max_run_seconds=6000),
            )

    def test_wrong_authorized_stage_is_refused(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "not scoped"):
            validate_phase11_training_budget(
                protocol(authorized=True, stage="one_candidate_full_training"),
                **settings(),
            )

    def test_retry_is_bounded_by_cumulative_gpu_minutes(self) -> None:
        validate_phase11_training_budget(
            protocol(authorized=True, include_history=True),
            **settings(max_run_seconds=810),
        )
        with self.assertRaisesRegex(ValueError, "cumulative 80"):
            validate_phase11_training_budget(
                protocol(authorized=True, include_history=True),
                **settings(max_run_seconds=815),
            )

    def test_time_cap_and_frozen_settings_are_enforced(self) -> None:
        with self.assertRaisesRegex(ValueError, "time cap"):
            validate_phase11_training_budget(
                protocol(authorized=True),
                **settings(max_run_seconds=1201),
            )
        with self.assertRaisesRegex(ValueError, "authorized value 48"):
            validate_phase11_training_budget(
                protocol(authorized=True),
                **settings(rollout_batch_size=8),
            )
        with self.assertRaisesRegex(ValueError, "num_rollout"):
            validate_phase11_training_budget(
                protocol(authorized=True),
                **settings(num_rollout=3),
            )


if __name__ == "__main__":
    unittest.main()
