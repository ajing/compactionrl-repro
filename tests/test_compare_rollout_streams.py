from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


MODULE_PATH = Path(__file__).parents[1] / "scripts" / "compare_rollout_streams.py"
SPEC = importlib.util.spec_from_file_location("compare_rollout_streams", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def artifact(task_ids, rewards=None, token_offset=0):
    rewards = rewards or [0.0] * len(task_ids)
    return {
        "samples": [
            {
                "rollout_id": rollout_id,
                "index": rollout_id,
                "status": "completed",
                "reward": reward,
                "tokens": [token_offset + rollout_id],
                "response": f"response-{token_offset + rollout_id}",
                "response_length": 1,
                "loss_mask": [1],
                "metadata": {"task_id": task_id},
            }
            for rollout_id, (task_id, reward) in enumerate(zip(task_ids, rewards))
        ]
    }


class CompareRolloutStreamsTests(unittest.TestCase):
    def test_matching_task_streams_pass(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = []
            for name, tasks in (
                ("base_52.json", ["a", "b"]),
                ("candidate_52.json", ["a", "b"]),
            ):
                path = root / name
                path.write_text(json.dumps(artifact(tasks)), encoding="utf-8")
                paths.append(str(path))
            result = MODULE.compare_streams([paths[0]], [paths[1]])

        self.assertTrue(result["all_task_streams_match"])
        self.assertEqual(result["logical_tasks"], 2)
        self.assertEqual(result["matching_outcome_updates"], 1)
        self.assertTrue(result["all_trajectories_match"])
        self.assertEqual(result["matching_trajectory_updates"], 1)

    def test_matching_tasks_with_different_rewards_are_distinguished(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "base_52.json"
            candidate = root / "candidate_52.json"
            base.write_text(
                json.dumps(artifact(["a", "b"], [1.0, 0.0])), encoding="utf-8"
            )
            candidate.write_text(
                json.dumps(artifact(["a", "b"], [0.0, 1.0])), encoding="utf-8"
            )
            result = MODULE.compare_streams([str(base)], [str(candidate)])

        self.assertTrue(result["all_task_streams_match"])
        self.assertEqual(result["matching_outcome_updates"], 0)
        self.assertEqual(result["by_update"][0]["base_positive_task_ids"], ["a"])
        self.assertEqual(
            result["by_update"][0]["candidate_positive_task_ids"], ["b"]
        )
        self.assertFalse(result["all_trajectories_match"])

    def test_matching_tasks_and_rewards_with_different_tokens_are_distinguished(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "base_52.json"
            candidate = root / "candidate_52.json"
            base.write_text(json.dumps(artifact(["a"], token_offset=10)), encoding="utf-8")
            candidate.write_text(
                json.dumps(artifact(["a"], token_offset=20)), encoding="utf-8"
            )
            result = MODULE.compare_streams([str(base)], [str(candidate)])

        self.assertTrue(result["all_task_streams_match"])
        self.assertEqual(result["matching_outcome_updates"], 1)
        self.assertFalse(result["all_trajectories_match"])
        self.assertEqual(result["matching_trajectory_updates"], 0)

    def test_reordered_task_stream_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "base_52.json"
            candidate = root / "candidate_52.json"
            base.write_text(json.dumps(artifact(["a", "b"])), encoding="utf-8")
            candidate.write_text(json.dumps(artifact(["b", "a"])), encoding="utf-8")
            result = MODULE.compare_streams([str(base)], [str(candidate)])

        self.assertFalse(result["all_task_streams_match"])

    def test_update_set_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "base_52.json"
            candidate = root / "candidate_53.json"
            base.write_text(json.dumps(artifact(["a"])), encoding="utf-8")
            candidate.write_text(json.dumps(artifact(["a"])), encoding="utf-8")
            with self.assertRaises(ValueError):
                MODULE.compare_streams([str(base)], [str(candidate)])


if __name__ == "__main__":
    unittest.main()
