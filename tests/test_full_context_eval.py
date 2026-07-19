from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest


MODULE_PATH = Path(__file__).parents[1] / "scripts" / "audit_full_context_eval.py"
SPEC = importlib.util.spec_from_file_location("audit_full_context_eval", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class FullContextEvalAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.manifest = {
            "full_context": True,
            "evaluation_profile": "fullctx4096",
            "eval_max_context_len": 4096,
            "compaction_config_path": "/workspace/compactionrl_full_context.yaml",
        }
        self.rows = [
            {
                "task_id": f"task-{index}",
                "compactions": 0,
                "summary_segments": 0,
                "summary_tokens": 0,
                "truncated": False,
            }
            for index in range(3)
        ]
        self.evaluation = {
            "tasks": 3,
            "task_rows": self.rows,
            "compacted_tasks": 0,
            "mean_compactions": 0,
            "mean_summary_tokens": 0,
            "truncated_rate": 0,
            "exact_matches": 1,
            "by_task_type": {},
        }

    def test_valid_control_passes(self) -> None:
        report = MODULE.audit_full_context(
            self.evaluation, self.manifest, expected_tasks=3
        )
        self.assertTrue(report["passed"])

    def test_compaction_or_truncation_fails(self) -> None:
        self.evaluation["compacted_tasks"] = 1
        self.rows[0]["compactions"] = 1
        self.evaluation["truncated_rate"] = 1 / 3
        self.rows[1]["truncated"] = True
        report = MODULE.audit_full_context(
            self.evaluation, self.manifest, expected_tasks=3
        )
        self.assertFalse(report["passed"])
        self.assertEqual(
            report["failed_checks"],
            ["zero_compactions", "context_budget_did_not_truncate"],
        )


if __name__ == "__main__":
    unittest.main()
