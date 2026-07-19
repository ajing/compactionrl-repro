import json
from pathlib import Path
import unittest

from scripts.build_plan_grammar_sft import build_messages, build_rows


ROOT = Path(__file__).resolve().parents[1]


class PlanGrammarSFTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source_rows = [
            json.loads(line)
            for line in (ROOT / "data/synthetic/train.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        cls.plan_row = next(
            row for row in cls.source_rows if row["metadata"]["task_type"] == "ordered_plan"
        )

    def test_action_protocol_and_terminal_answer_are_supervised(self) -> None:
        messages = build_messages(self.plan_row)
        assistant = [message for message in messages if message["role"] == "assistant"]
        self.assertGreater(len(assistant), 10)
        self.assertTrue(all(message["step_loss_mask"] == 1 for message in assistant))
        self.assertTrue(all(message["content"] == "next" for message in assistant[:-1]))
        self.assertEqual(assistant[-1]["step_loss_mask"], 1)
        self.assertEqual(assistant[-1]["content"], self.plan_row["label"])

    def test_terminal_instruction_uses_fixed_example_without_answer_leak(self) -> None:
        messages = build_messages(self.plan_row)
        terminal = messages[-2]["content"]
        self.assertIn("prepare-12345>migrate-23456>verify-34567", terminal)
        self.assertNotIn(self.plan_row["label"], terminal)
        self.assertNotIn(self.plan_row["metadata"]["answer"]["plan"], terminal)

    def test_builder_selects_train_ordered_plans_only(self) -> None:
        built = build_rows(self.source_rows)
        self.assertEqual(len(built), 80)
        self.assertTrue(
            all(row["metadata"]["source_task_id"].endswith("ordered_plan") for row in built)
        )
        self.assertTrue(all(row["metadata"]["source_split"] == "train" for row in built))
        self.assertTrue(
            all(
                row["metadata"]["supervision"]
                == "action_protocol_and_terminal_plan_json"
                for row in built
            )
        )


if __name__ == "__main__":
    unittest.main()
