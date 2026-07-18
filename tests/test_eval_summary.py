import importlib.util
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).parents[1] / "scripts" / "summarize_eval_rollout.py"
SPEC = importlib.util.spec_from_file_location("summarize_eval_rollout", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def sample(rollout_id, index, kind, reward, metadata, *, status="completed", response_length=4):
    return {
        "rollout_id": rollout_id,
        "index": index,
        "status": status,
        "reward": reward,
        "response_length": response_length,
        "metadata": {"compactionrl_segment_kind": kind, **metadata},
    }


class EvalSummaryTests(unittest.TestCase):
    def test_groups_compact_siblings_by_logical_task(self):
        common = {
            "task_id": "dev-0",
            "task_type": "early_fact",
            "compactionrl_compactions_used": 1,
            "compactionrl_action_count": 8,
            "compactionrl_invalid_command_count": 1,
            "compactionrl_termination_reason": "correct",
            "compactionrl_early_submit": False,
            "compactionrl_end_observed": True,
            "compactionrl_records_observed": 7,
        }
        samples = [
            sample(0, 0, "execution", 1.0, common),
            sample(0, 1, "summary", 1.0, common, response_length=12),
            sample(0, 2, "execution", 1.0, common),
            sample(
                1,
                3,
                "execution",
                0.0,
                {
                    **common,
                    "task_id": "dev-1",
                    "task_type": "latest_update",
                    "compactionrl_compactions_used": 0,
                    "compactionrl_action_count": 2,
                    "compactionrl_invalid_command_count": 0,
                    "compactionrl_termination_reason": "early_submit",
                    "compactionrl_early_submit": True,
                },
            ),
        ]
        original = MODULE.load_artifact
        MODULE.load_artifact = lambda _path: {"samples": samples}
        try:
            result = MODULE.summarize_eval("fake.pt")
        finally:
            MODULE.load_artifact = original

        self.assertEqual(result["tasks"], 2)
        self.assertEqual(result["exact_match_rate"], 0.5)
        self.assertEqual(result["compacted_tasks"], 1)
        self.assertEqual(result["accuracy_conditioned_on_compaction"], 1.0)
        self.assertEqual(result["mean_summary_tokens"], 6.0)
        self.assertEqual(result["invalid_command_rate"], 0.1)
        self.assertEqual(result["early_submit_rate"], 0.5)
        self.assertEqual(result["by_task_type"]["early_fact"]["exact_match_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
