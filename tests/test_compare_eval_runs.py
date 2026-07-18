from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest


MODULE_PATH = Path(__file__).parents[1] / "scripts" / "compare_eval_runs.py"
SPEC = importlib.util.spec_from_file_location("compare_eval_runs", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def evaluation(rows, *, exact_rate, invalid_rate):
    return {
        "checkpoint_run_id": "checkpoint",
        "task_rows": rows,
        "exact_match_rate": exact_rate,
        "accuracy_conditioned_on_compaction": exact_rate,
        "mean_compactions": 1.0,
        "mean_summary_tokens": 10.0,
        "invalid_command_rate": invalid_rate,
        "early_submit_rate": 0.0,
        "truncated_rate": 0.0,
    }


class CompareEvalRunsTests(unittest.TestCase):
    def test_paired_outcomes_and_metric_deltas(self) -> None:
        base = evaluation(
            [
                {"task_id": "a", "task_type": "early", "exact_match": False},
                {"task_id": "b", "task_type": "early", "exact_match": True},
                {"task_id": "c", "task_type": "latest", "exact_match": True},
                {"task_id": "d", "task_type": "latest", "exact_match": False},
            ],
            exact_rate=0.5,
            invalid_rate=0.2,
        )
        candidate = evaluation(
            [
                {"task_id": "a", "task_type": "early", "exact_match": True},
                {"task_id": "b", "task_type": "early", "exact_match": False},
                {"task_id": "c", "task_type": "latest", "exact_match": True},
                {"task_id": "d", "task_type": "latest", "exact_match": False},
            ],
            exact_rate=0.5,
            invalid_rate=0.1,
        )
        result = MODULE.compare(base, candidate)
        self.assertEqual(result["paired_exact_match"]["improved"], 1)
        self.assertEqual(result["paired_exact_match"]["regressed"], 1)
        self.assertEqual(result["paired_exact_match"]["mcnemar_exact_two_sided_p"], 1.0)
        self.assertAlmostEqual(result["metric_deltas"]["invalid_command_rate"]["delta"], -0.1)

    def test_task_set_mismatch_is_rejected(self) -> None:
        base = evaluation([{"task_id": "a", "task_type": "x", "exact_match": False}], exact_rate=0, invalid_rate=0)
        candidate = evaluation([{"task_id": "b", "task_type": "x", "exact_match": False}], exact_rate=0, invalid_rate=0)
        with self.assertRaises(ValueError):
            MODULE.compare(base, candidate)


if __name__ == "__main__":
    unittest.main()
