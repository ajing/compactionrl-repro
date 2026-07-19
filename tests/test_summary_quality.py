from __future__ import annotations

import json
import unittest

from scripts.analyze_summary_quality import analyze


class SummaryQualityTests(unittest.TestCase):
    def test_detects_preservation_invention_and_repetition(self) -> None:
        label = json.dumps({"plan": "prepare-1>migrate-2>verify-3"})
        trace = {
            "groups": [
                {
                    "segments": [
                        {
                            "kind": "execution",
                            "prompt_tail": "",
                            "response": "Required prepare-1 then migrate-2",
                        },
                        {
                            "kind": "summary",
                            "label": label,
                            "response": "prepare-1 prepare-1 verify-999\nnext",
                            "response_length": 5,
                            "reward": 0.0,
                            "segment_order": 1,
                            "task_id": "task-1",
                            "prompt_tail": "",
                        },
                    ]
                }
            ]
        }
        report = analyze(trace)
        row = report["rows"][0]
        self.assertEqual(row["seen_milestones"], ["prepare-1", "migrate-2"])
        self.assertEqual(row["preserved_milestones"], ["prepare-1"])
        self.assertEqual(row["milestone_recall"], 0.5)
        self.assertEqual(row["invented_plan_tokens"], ["verify-999"])
        self.assertEqual(row["repeated_plan_tokens"], {"prepare-1": 2})
        self.assertTrue(row["contains_next_line"])


if __name__ == "__main__":
    unittest.main()
