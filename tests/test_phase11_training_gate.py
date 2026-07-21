from __future__ import annotations

import copy
import unittest

from scripts.audit_phase11_training_gate import audit_stage2a_gate, audit_stage2b_gate


def evidence() -> dict:
    return {
        "run_result": {"run_id": "candidate", "run_dir": "/results/runs/candidate"},
        "curve": {
            "updates": 13,
            "curve": [{"update": update} for update in range(13)],
        },
        "value": {
            "arms": {
                "run": {
                    "actor_update_count": 1,
                    "critic_update_count": 26,
                    "actor_training": {
                        "mean_grad_norm": 1.5,
                        "min_summary_kl_token_fraction": 0.2,
                        "objective_parity": {
                            "checked_updates": 1,
                            "max_abs_residual": 1e-8,
                        },
                    },
                    "critic": {"mean_grad_norm": 2.5},
                }
            }
        },
        "fidelity": {"passed": True},
        "e2e": {"passed": True, "failed_checks": []},
        "trajectories": {
            "comparison_scope": "candidate_prefix_of_base",
            "updates": 13,
            "logical_tasks": 624,
            "all_task_streams_match": True,
            "all_trajectories_match": True,
        },
        "strict_intervention": {
            "passed": True,
            "failed_checks": [],
            "summary": {"summary_kl_tokens": 42},
        },
    }


class Phase11TrainingGateTests(unittest.TestCase):
    def test_complete_evidence_passes_but_does_not_authorize_next_stage(self) -> None:
        report = audit_stage2a_gate(**evidence())
        self.assertTrue(report["passed"])
        self.assertEqual(report["status"], "passed")
        self.assertFalse(report["next_stage_authorized"])
        self.assertFalse(report["evaluation_authorized"])

    def test_any_failed_invariant_closes_gate(self) -> None:
        payload = copy.deepcopy(evidence())
        payload["value"]["arms"]["run"]["critic_update_count"] = 24
        report = audit_stage2a_gate(**payload)
        self.assertFalse(report["passed"])
        self.assertIn("exact_optimizer_update_counts", report["failed_checks"])

    def test_nonfinite_summary_fraction_closes_gate(self) -> None:
        payload = copy.deepcopy(evidence())
        payload["value"]["arms"]["run"]["actor_training"][
            "min_summary_kl_token_fraction"
        ] = float("nan")
        report = audit_stage2a_gate(**payload)
        self.assertFalse(report["passed"])
        self.assertIn(
            "summary_kl_fraction_finite_and_nonzero", report["failed_checks"]
        )

    def test_continuation_requires_exact_interval_and_aggregate_updates(self) -> None:
        report = audit_stage2b_gate(
            {
                "run_id": "continued",
                "run_dir": "/results/runs/continued",
                "resume_run_dir": "/results/runs/stage2a",
                "start_rollout_id": 13,
                "effective_num_rollout": 23,
            },
            {
                "updates": 23,
                "curve": [{"update": update} for update in range(13, 36)],
            },
            {
                "arms": {
                    "run": {
                        "actor_update_count": 5,
                        "critic_update_count": 46,
                        "actor_training": {
                            "mean_grad_norm": 1.0,
                            "min_summary_kl_token_fraction": 0.1,
                            "objective_parity": {
                                "checked_updates": 5,
                                "max_abs_residual": 1e-8,
                            },
                        },
                        "critic": {"mean_grad_norm": 2.0},
                    }
                }
            },
            {"passed": True},
            {"passed": True, "failed_checks": []},
            {
                "comparison_scope": "candidate_contiguous_subset_of_base",
                "updates": 23,
                "logical_tasks": 1104,
                "all_task_streams_match": True,
                "all_trajectories_match": False,
            },
        )
        self.assertTrue(report["passed"])
        self.assertEqual(report["total_actor_optimizer_updates"], 6)
        self.assertEqual(report["total_critic_optimizer_updates"], 72)
        self.assertFalse(report["evaluation_authorized"])


if __name__ == "__main__":
    unittest.main()
