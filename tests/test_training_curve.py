from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from scripts.summarize_training_curve import summarize_rollout


class TrainingCurveTests(unittest.TestCase):
    def test_task_success_is_distinct_from_fractional_shaped_reward(self) -> None:
        common = {
            "task_type": "ordered_plan",
            "compactionrl_compactions_used": 1,
            "compactionrl_task_reward": 1.0,
            "compactionrl_summary_fidelity_multiplier": 0.5,
        }
        artifact = {
            "samples": [
                {
                    "rollout_id": 0,
                    "status": "completed",
                    "reward": 0.5,
                    "metadata": {**common, "compactionrl_segment_kind": "execution"},
                },
                {
                    "rollout_id": 0,
                    "status": "completed",
                    "reward": 0.5,
                    "metadata": {**common, "compactionrl_segment_kind": "summary"},
                },
                {
                    "rollout_id": 1,
                    "status": "completed",
                    "reward": 0.0,
                    "metadata": {
                        **common,
                        "compactionrl_task_reward": 0.0,
                        "compactionrl_summary_fidelity_multiplier": 1.0,
                        "compactionrl_segment_kind": "execution",
                    },
                },
            ]
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rollout_7.json"
            path.write_text(json.dumps(artifact), encoding="utf-8")
            result = summarize_rollout(str(path))
            thresholded = summarize_rollout(
                str(path), actor_reward_threshold=0.9
            )
        self.assertEqual(result["update"], 7)
        self.assertEqual(result["task_successes"], 1)
        self.assertEqual(result["positive_logical_rollouts"], 1)
        self.assertEqual(result["actor_eligible_logical_rollouts"], 1)
        self.assertEqual(result["exact_match_rate"], 0.5)
        self.assertEqual(result["mean_shaped_reward"], 0.25)
        self.assertEqual(result["mean_summary_fidelity_multiplier"], 0.75)

        self.assertEqual(thresholded["positive_logical_rollouts"], 1)
        self.assertEqual(thresholded["actor_eligible_logical_rollouts"], 0)
        self.assertEqual(thresholded["actor_reward_threshold"], 0.9)

    def test_negative_dense_rewards_are_counted_without_losing_task_success(self) -> None:
        artifact = {
            "samples": [
                {
                    "rollout_id": 0,
                    "status": "completed",
                    "reward": -0.5,
                    "metadata": {
                        "task_type": "ordered_plan",
                        "compactionrl_compactions_used": 1,
                        "compactionrl_task_reward": 0.0,
                        "compactionrl_summary_fidelity_multiplier": 0.5,
                        "compactionrl_segment_kind": "execution",
                    },
                }
            ]
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rollout_8.json"
            path.write_text(json.dumps(artifact), encoding="utf-8")
            result = summarize_rollout(str(path))
        self.assertEqual(result["task_successes"], 0)
        self.assertEqual(result["positive_logical_rollouts"], 0)
        self.assertEqual(result["negative_reward_logical_rollouts"], 1)
        self.assertEqual(result["zero_reward_logical_rollouts"], 0)
        self.assertEqual(result["mean_shaped_reward"], -0.5)
