from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from scripts.audit_fidelity_rewards import audit_paths


def artifact(
    reward: float = 2 / 3,
    *,
    mode: str = "ordered_plan_fidelity",
    task_reward: float = 1.0,
) -> dict:
    record = {
        "compaction_index": 0,
        "records_observed": 1,
        "expected_tokens": ["prepare-11111"],
        "extracted_tokens": ["prepare-11111", "prepare-11111"],
        "preserved_tokens": ["prepare-11111"],
        "invented_tokens": [],
        "repeated_tokens": ["prepare-11111"],
        "precision": 0.5,
        "recall": 1.0,
        "f1": 2 / 3,
    }
    common = {
        "task_type": "ordered_plan",
        "answer": {"plan": "prepare-11111"},
        "relevant_event_indices": [0],
        "compactionrl_summary_reward_mode": mode,
        "compactionrl_summary_reward_aggregation": "minimum",
        "compactionrl_task_reward": task_reward,
        "compactionrl_summary_fidelity_multiplier": 2 / 3,
        "compactionrl_summary_fidelity_records": [record],
    }
    samples = []
    for index, kind in enumerate(("execution", "summary", "execution")):
        metadata = {**common, "compactionrl_segment_kind": kind}
        if kind == "summary":
            metadata["compactionrl_summary_fidelity"] = record
        samples.append(
            {
                "rollout_id": 7,
                "index": 7000 + index,
                "status": "completed",
                "reward": reward,
                "response": (
                    "prepare-11111 prepare-11111" if kind == "summary" else "next"
                ),
                "metadata": metadata,
            }
        )
    return {"samples": samples}


class FidelityRewardAuditTests(unittest.TestCase):
    def test_reconstructs_valid_shared_scalar_reward(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rollout_0.json"
            path.write_text(json.dumps(artifact()), encoding="utf-8")
            result = audit_paths([str(path)])
        self.assertTrue(result["passed"])
        self.assertEqual(result["logical_rollouts"], 1)
        self.assertEqual(result["compacted_logical_rollouts"], 1)
        self.assertEqual(result["nontrivially_shaped_rewards"], 1)
        successful = result["summary_fidelity_multiplier_distribution"]["successful"]
        self.assertEqual(successful["count"], 1)
        self.assertAlmostEqual(successful["quantiles"]["q50"], 2 / 3)
        self.assertEqual(successful["counts_at_or_above"]["0.50"], 1)
        self.assertEqual(successful["counts_at_or_above"]["0.75"], 0)

    def test_rejects_tampered_reward(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rollout_0.json"
            path.write_text(json.dumps(artifact(reward=1.0)), encoding="utf-8")
            result = audit_paths([str(path)])
        self.assertFalse(result["passed"])
        self.assertIn("shaped_reward_mismatch", {row["error"] for row in result["errors"]})

    def test_reconstructs_dense_negative_failure_reward(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rollout_0.json"
            path.write_text(
                json.dumps(
                    artifact(
                        reward=-1 / 3,
                        mode="ordered_plan_dense_failure_fidelity",
                        task_reward=0.0,
                    )
                ),
                encoding="utf-8",
            )
            result = audit_paths([str(path)])
        self.assertTrue(result["passed"])
        self.assertEqual(result["negative_shaped_rewards"], 1)
        self.assertEqual(result["positive_shaped_rewards"], 0)
        self.assertEqual(
            result["summary_fidelity_multiplier_distribution"]["failed"]["count"],
            1,
        )
        self.assertEqual(
            result["reward_modes"],
            ["ordered_plan_dense_failure_fidelity"],
        )


if __name__ == "__main__":
    unittest.main()
