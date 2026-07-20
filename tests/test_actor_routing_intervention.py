from __future__ import annotations

import copy
import unittest

from scripts.audit_actor_routing_intervention import audit_intervention


def rollout_dump() -> dict:
    return {
        "samples": [
            {
                "rollout_id": rollout_id,
                "index": rollout_id * 2 + segment,
                "status": "completed",
                "response_length": 1,
                "tokens": [rollout_id, segment],
                "response": f"r{rollout_id}s{segment}",
                "loss_mask": [1],
                "reward": reward,
                "metadata": {
                    "task_id": f"task-{rollout_id}",
                    "compactionrl_segment_kind": (
                        "execution" if segment == 0 else "summary"
                    ),
                    "compactionrl_segment_order": segment,
                },
            }
            for rollout_id, reward in ((0, -0.5), (1, 0.75))
            for segment in (0, 1)
        ]
    }


def train_dump(*, route_nonpositive: bool) -> dict:
    rollout_ids = [0, 0, 1, 1]
    advantages = [[-0.4], [-0.5], [0.6], [0.7]]
    if route_nonpositive:
        advantages[0] = [0.0]
        advantages[1] = [0.0]
    return {
        "rollout_data": {
            "rollout_ids": rollout_ids,
            "sample_indices": [0, 1, 2, 3],
            "raw_reward": [[0.0], [-0.5], [0.0], [0.75]],
            "rewards": [[-0.5], [-0.5], [0.75], [0.75]],
            "values": [[0.1], [0.2], [0.3], [0.4]],
            "returns": [[-0.3], [-0.3], [0.9], [1.1]],
            "advantages": advantages,
            "loss_masks": [[1], [1], [1], [1]],
        }
    }


class ActorRoutingInterventionAuditTest(unittest.TestCase):
    def test_accepts_actor_only_difference(self) -> None:
        report = audit_intervention(
            rollout_dump(),
            rollout_dump(),
            train_dump(route_nonpositive=False),
            train_dump(route_nonpositive=True),
        )
        self.assertTrue(report["passed"], report["failed_checks"])
        self.assertEqual(report["summary"]["positive_logical_rollouts"], 1)
        self.assertEqual(report["summary"]["nonpositive_logical_rollouts"], 1)

    def test_rejects_changed_return(self) -> None:
        candidate = train_dump(route_nonpositive=True)
        candidate["rollout_data"]["returns"][0][0] += 0.1
        report = audit_intervention(
            rollout_dump(),
            rollout_dump(),
            train_dump(route_nonpositive=False),
            candidate,
        )
        self.assertFalse(report["passed"])
        self.assertIn(
            "returns_identical_after_actor_routing", report["failed_checks"]
        )

    def test_accepts_stricter_positive_fidelity_threshold(self) -> None:
        control = train_dump(route_nonpositive=False)
        candidate = train_dump(route_nonpositive=False)
        for payload in (control, candidate):
            payload["rollout_data"]["raw_reward"] = [
                [0.0],
                [0.75],
                [0.0],
                [1.0],
            ]
            payload["rollout_data"]["rewards"] = [
                [0.75],
                [0.75],
                [1.0],
                [1.0],
            ]
        candidate["rollout_data"]["advantages"][0] = [0.0]
        candidate["rollout_data"]["advantages"][1] = [0.0]
        report = audit_intervention(
            rollout_dump(),
            rollout_dump(),
            control,
            candidate,
            control_reward_threshold=0.0,
            candidate_reward_threshold=0.999,
        )
        self.assertTrue(report["passed"], report["failed_checks"])
        self.assertEqual(
            report["summary"]["control_only_enabled_logical_rollouts"], 1
        )
        self.assertIn(
            "candidate_at_or_below_threshold_actor_advantages_zero",
            {check["name"] for check in report["checks"] if check["passed"]},
        )

    def test_rejects_nonpositive_advantage_leak(self) -> None:
        candidate = train_dump(route_nonpositive=True)
        candidate["rollout_data"]["advantages"][0][0] = -0.1
        report = audit_intervention(
            rollout_dump(),
            rollout_dump(),
            train_dump(route_nonpositive=False),
            candidate,
        )
        self.assertFalse(report["passed"])
        self.assertIn(
            "candidate_nonpositive_actor_advantages_zero",
            report["failed_checks"],
        )

    def test_rejects_changed_trajectory(self) -> None:
        changed = copy.deepcopy(rollout_dump())
        changed["samples"][0]["tokens"] = [999]
        report = audit_intervention(
            rollout_dump(),
            changed,
            train_dump(route_nonpositive=False),
            train_dump(route_nonpositive=True),
        )
        self.assertFalse(report["passed"])
        self.assertIn(
            "rollout_trajectories_identical_before_intervention",
            report["failed_checks"],
        )


if __name__ == "__main__":
    unittest.main()
