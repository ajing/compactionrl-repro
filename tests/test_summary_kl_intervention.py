from __future__ import annotations

import copy
import unittest

from scripts.audit_summary_kl_intervention import audit_summary_kl_intervention


def rollout_dump() -> dict:
    return {
        "samples": [
            {
                "rollout_id": rollout_id,
                "index": rollout_id * 1000 + segment,
                "status": "completed",
                "response_length": 2,
                "tokens": [rollout_id, segment, 9],
                "response": f"r{rollout_id}s{segment}",
                "loss_mask": [1, 1],
                "reward": reward,
                "metadata": {
                    "task_id": f"task-{rollout_id}",
                    "compactionrl_segment_kind": (
                        "execution" if segment == 0 else "summary"
                    ),
                    "compactionrl_segment_order": segment,
                },
            }
            for rollout_id, reward in ((7, -0.5), (8, 1.0))
            for segment in (0, 1)
        ]
    }


def train_dump(*, summary_kl: bool) -> dict:
    rollout_data = {
        "rollout_ids": [7, 7, 8, 8],
        "sample_indices": [7000, 7001, 8000, 8001],
        "raw_reward": [[0.0], [-0.5], [0.0], [1.0]],
        "rewards": [[-0.5], [-0.5], [1.0], [1.0]],
        "values": [[0.1, 0.2], [0.2, 0.3], [0.3, 0.4], [0.4, 0.5]],
        "returns": [[-0.3, -0.4], [-0.2, -0.3], [0.8, 0.9], [1.0, 1.1]],
        "advantages": [[-0.4, -0.6], [-0.4, -0.6], [0.5, 0.5], [0.6, 0.6]],
        "loss_masks": [[1, 1], [1, 1], [1, 1], [1, 1]],
        "rollout_mask_sums": [[4], [4], [4], [4]],
    }
    if summary_kl:
        rollout_data["compactionrl_kl_loss_masks"] = [
            [0, 0],
            [1, 1],
            [0, 0],
            [1, 1],
        ]
    return {"rollout_data": rollout_data}


class SummaryKLInterventionTests(unittest.TestCase):
    def test_accepts_only_summary_kl_mask_difference(self) -> None:
        report = audit_summary_kl_intervention(
            rollout_dump(),
            rollout_dump(),
            train_dump(summary_kl=False),
            train_dump(summary_kl=True),
        )
        self.assertTrue(report["passed"], report["failed_checks"])
        self.assertEqual(report["summary"]["summary_kl_tokens"], 4)
        self.assertEqual(report["summary"]["actor_denominator_tokens"], 8)

    def test_rejects_execution_kl_or_summary_denominator(self) -> None:
        candidate = train_dump(summary_kl=True)
        candidate["rollout_data"]["compactionrl_kl_loss_masks"][0] = [1, 1]
        candidate["rollout_data"]["rollout_mask_sums"][1] = [2]
        report = audit_summary_kl_intervention(
            rollout_dump(),
            rollout_dump(),
            train_dump(summary_kl=False),
            candidate,
        )
        self.assertFalse(report["passed"])
        self.assertIn("candidate_kl_mask_is_summary_only", report["failed_checks"])
        self.assertIn(
            "candidate_kl_uses_original_actor_denominator",
            report["failed_checks"],
        )

    def test_rejects_changed_value_or_return_tensor(self) -> None:
        candidate = train_dump(summary_kl=True)
        candidate["rollout_data"]["values"][0][0] += 0.1
        candidate["rollout_data"]["returns"][1][1] += 0.1
        report = audit_summary_kl_intervention(
            rollout_dump(),
            copy.deepcopy(rollout_dump()),
            train_dump(summary_kl=False),
            candidate,
        )
        self.assertFalse(report["passed"])
        self.assertIn("values_identical", report["failed_checks"])
        self.assertIn("returns_identical", report["failed_checks"])


if __name__ == "__main__":
    unittest.main()
