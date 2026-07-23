from __future__ import annotations

import copy
import json
from pathlib import Path
import unittest

from compactionrl.phase11_budget import (
    validate_phase11_evaluation_budget,
    validate_phase11_training_budget,
)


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
    gate = payload["cost_gate"]
    gate["modal_run_authorized"] = authorized
    gate["authorized_stage"] = stage
    if stage == "single_actor_update_preflight":
        gate["authorization_scope"] = copy.deepcopy(
            gate["preflight_authorization_scope"]
        )
        gate["attempt_history"] = (
            gate["attempt_history"][:1] if include_history else []
        )
    elif stage == "matched_update12_gate":
        gate["authorization_scope"] = copy.deepcopy(
            gate["stage2a_authorization_scope"]
        )
        gate["stage2a_attempt_history"] = []
    elif stage == "resume_candidate_to_update35":
        run_dir = "/results/runs/stage2a-passed"
        gate["authorization_scope"] = {
            "stage": stage,
            "num_rollout": 36,
            "critic_only_steps": 12,
            "rollout_batch_size": 48,
            "training_subprocess_cap_seconds": 3600,
            "maximum_training_gpu_minutes": 240,
            "maximum_stage_attempts": 1,
            "continuation_authorized": True,
            "evaluation_authorized": False,
        }
        payload["stage2a_result"] = {
            "status": "passed",
            "strict_update12_tensor_audit_passed": True,
            "candidate_run_dir": run_dir,
        }
        gate["stage2b_attempt_history"] = []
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
        "resume_run_dir": "",
    }
    payload.update(overrides)
    return payload


def evaluation_protocol(*, authorized: bool) -> dict:
    payload = protocol(authorized=False)
    gate = payload["cost_gate"]
    gate["modal_evaluation_authorized"] = authorized
    gate["authorized_evaluation_stage"] = "reused_phase10_dev_screen"
    scope = copy.deepcopy(gate["dev_screen_authorization_scope"])
    scope["stage"] = "reused_phase10_dev_screen"
    scope["evaluation_authorized"] = True
    gate["evaluation_authorization_scope"] = scope
    gate["evaluation_attempt_history"] = []
    return payload


def evaluation_settings(**overrides) -> dict:
    payload = {
        "checkpoint_run_dir": (
            "/results/runs/"
            "20260722T005856Z_fb0d3c3a2b84_full_planphase11summarykl_s223"
        ),
        "checkpoint_iteration": 35,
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
        "max_eval_seconds": 600,
    }
    payload.update(overrides)
    return payload


class Phase11BudgetTests(unittest.TestCase):
    def test_matched_control_postmortem_uses_exact_control_checkpoint(self) -> None:
        evaluation = evaluation_protocol(authorized=True)
        gate = evaluation["cost_gate"]
        gate["authorized_evaluation_stage"] = "matched_no_kl_control_postmortem"
        gate["evaluation_authorization_scope"]["stage"] = (
            "matched_no_kl_control_postmortem"
        )
        control_run = evaluation["historical_matched_control"]["run_dir"]
        gate["evaluation_authorization_scope"]["checkpoint_run_dir"] = control_run
        gate["evaluation_authorization_scope"]["maximum_stage_attempts"] = 1
        gate["evaluation_authorization_scope"][
            "maximum_cumulative_evaluation_gpu_minutes"
        ] = 20
        gate["matched_control_evaluation_attempt_history"] = []
        validate_phase11_evaluation_budget(
            evaluation,
            **evaluation_settings(checkpoint_run_dir=control_run),
        )
        with self.assertRaisesRegex(ValueError, "frozen evaluation settings"):
            validate_phase11_evaluation_budget(
                evaluation,
                **evaluation_settings(
                    checkpoint_run_dir=evaluation["stage2b_result"][
                        "candidate_run_dir"
                    ]
                ),
            )

    def test_evaluation_hold_refuses_before_gpu_allocation(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "evaluation is on hold"):
            validate_phase11_evaluation_budget(
                evaluation_protocol(authorized=False), **evaluation_settings()
            )

    def test_exact_dev_screen_is_bounded_and_attempt_limited(self) -> None:
        evaluation = evaluation_protocol(authorized=True)
        validate_phase11_evaluation_budget(evaluation, **evaluation_settings())
        with self.assertRaisesRegex(ValueError, "frozen evaluation settings"):
            validate_phase11_evaluation_budget(
                evaluation, **evaluation_settings(dataset_name="synthetic_phase11")
            )
        with self.assertRaisesRegex(ValueError, "cannot exceed 600"):
            validate_phase11_evaluation_budget(
                evaluation, **evaluation_settings(max_eval_seconds=601)
            )
        evaluation["cost_gate"]["evaluation_attempt_history"] = [
            {"evaluation_gpu_minutes_upper_bound": 1}
        ]
        validate_phase11_evaluation_budget(
            evaluation, **evaluation_settings()
        )
        evaluation["cost_gate"]["evaluation_attempt_history"] = [
            {"evaluation_gpu_minutes_upper_bound": 6.2}
        ]
        with self.assertRaisesRegex(ValueError, "cumulative"):
            validate_phase11_evaluation_budget(
                evaluation, **evaluation_settings()
            )
        evaluation["cost_gate"]["evaluation_attempt_history"] = [
            {"evaluation_gpu_minutes_upper_bound": 1},
            {"evaluation_gpu_minutes_upper_bound": 1},
        ]
        with self.assertRaisesRegex(RuntimeError, "no authorized attempt"):
            validate_phase11_evaluation_budget(
                evaluation, **evaluation_settings()
            )

    def test_hold_refuses_before_schedule_validation(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "on hold"):
            validate_phase11_training_budget(protocol(authorized=False), **settings())

    def test_exact_preflight_passes_but_full_schedule_is_refused(self) -> None:
        validate_phase11_training_budget(protocol(authorized=True), **settings())
        with self.assertRaisesRegex(ValueError, "num_rollout"):
            validate_phase11_training_budget(
                protocol(authorized=True),
                **settings(num_rollout=36, critic_only_steps=12),
            )

    def test_preflight_retry_cap_is_cumulative_and_attempt_bounded(self) -> None:
        validate_phase11_training_budget(
            protocol(authorized=True, include_history=True),
            **settings(max_run_seconds=810),
        )
        with self.assertRaisesRegex(ValueError, "retry max_run_seconds"):
            validate_phase11_training_budget(
                protocol(authorized=True, include_history=True),
                **settings(max_run_seconds=811),
            )

    def test_matched_update12_gate_is_exact_and_cannot_resume(self) -> None:
        stage2a = protocol(authorized=True, stage="matched_update12_gate")
        validate_phase11_training_budget(
            stage2a,
            **settings(
                num_rollout=13,
                critic_only_steps=12,
                max_run_seconds=2400,
            ),
        )
        with self.assertRaisesRegex(ValueError, "frozen warm start"):
            validate_phase11_training_budget(
                stage2a,
                **settings(
                    num_rollout=13,
                    critic_only_steps=12,
                    max_run_seconds=2400,
                    resume_run_dir="/results/runs/preflight",
                ),
            )
        with self.assertRaisesRegex(ValueError, "cannot exceed 2400"):
            validate_phase11_training_budget(
                stage2a,
                **settings(
                    num_rollout=13,
                    critic_only_steps=12,
                    max_run_seconds=2401,
                ),
            )
        stage2a["cost_gate"]["stage2a_attempt_history"] = [
            {"training_gpu_minutes_upper_bound": 10}
        ]
        with self.assertRaisesRegex(RuntimeError, "no authorized attempt"):
            validate_phase11_training_budget(
                stage2a,
                **settings(
                    num_rollout=13,
                    critic_only_steps=12,
                    max_run_seconds=2400,
                ),
            )

    def test_continuation_requires_passed_gate_and_exact_resume(self) -> None:
        continuation = protocol(
            authorized=True,
            stage="resume_candidate_to_update35",
        )
        validate_phase11_training_budget(
            continuation,
            **settings(
                num_rollout=36,
                critic_only_steps=12,
                max_run_seconds=3600,
                resume_run_dir="/results/runs/stage2a-passed",
            ),
        )
        with self.assertRaisesRegex(ValueError, "audited stage-2a"):
            validate_phase11_training_budget(
                continuation,
                **settings(
                    num_rollout=36,
                    critic_only_steps=12,
                    max_run_seconds=3600,
                    resume_run_dir="/results/runs/different",
                ),
            )
        continuation["stage2a_result"]["strict_update12_tensor_audit_passed"] = False
        with self.assertRaisesRegex(RuntimeError, "strict update-12"):
            validate_phase11_training_budget(
                continuation,
                **settings(
                    num_rollout=36,
                    critic_only_steps=12,
                    max_run_seconds=3600,
                    resume_run_dir="/results/runs/stage2a-passed",
                ),
            )
        continuation = protocol(
            authorized=True,
            stage="resume_candidate_to_update35",
        )
        continuation["cost_gate"]["stage2b_attempt_history"] = [
            {"training_gpu_minutes_upper_bound": 10}
        ]
        with self.assertRaisesRegex(RuntimeError, "no authorized attempt"):
            validate_phase11_training_budget(
                continuation,
                **settings(
                    num_rollout=36,
                    critic_only_steps=12,
                    max_run_seconds=3600,
                    resume_run_dir="/results/runs/stage2a-passed",
                ),
            )

    def test_scope_and_frozen_settings_are_enforced(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "scope"):
            validate_phase11_training_budget(
                protocol(authorized=True, stage="unsupported"),
                **settings(),
            )
        with self.assertRaisesRegex(ValueError, "frozen training settings"):
            validate_phase11_training_budget(
                protocol(authorized=True),
                **settings(rollout_batch_size=8),
            )


if __name__ == "__main__":
    unittest.main()
