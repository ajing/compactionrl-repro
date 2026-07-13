from __future__ import annotations

import unittest

from compactionrl.compaction import CompactionConfig, CompactionController, HistoryStep, Message


def character_count(messages) -> int:
    return sum(len(message.content) for message in messages)


class CompactionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.controller = CompactionController(
            CompactionConfig(context_budget=30, trigger_threshold=5, keep_recent_steps=2, max_compactions=3),
            character_count,
            summary_instruction="summarize",
            resume_builder=lambda summary: summary,
        )

    def test_strict_trigger_and_limit(self) -> None:
        at_boundary = (Message("system", "s" * 10), Message("user", "u" * 15))
        self.assertFalse(self.controller.should_compact(at_boundary, compactions_used=0))
        over_boundary = at_boundary + (Message("assistant", "x"),)
        self.assertTrue(self.controller.should_compact(over_boundary, compactions_used=0))
        self.assertFalse(self.controller.should_compact(over_boundary, compactions_used=3))

    def test_atomic_steps_and_tail_reduction(self) -> None:
        steps = (
            HistoryStep(Message("assistant", "a" * 8), Message("tool", "o" * 8)),
            HistoryStep(Message("assistant", "b" * 8), Message("tool", "p" * 8)),
        )
        reconstructed = self.controller.reconstruct(system_prompt="sys", summary="summary", steps=steps)
        # system(3) + summary(7) + one atomic step(16) fits; two steps(32) do not.
        self.assertEqual(reconstructed.kept_steps, 1)
        self.assertEqual(reconstructed.dropped_steps, 1)
        self.assertEqual([message.role for message in reconstructed.messages], ["system", "user", "assistant", "tool"])

    def test_summary_prompt_is_appended(self) -> None:
        history = (Message("system", "s"), Message("user", "u"))
        prompted = self.controller.summary_prompt(history)
        self.assertEqual(prompted[:-1], history)
        self.assertEqual(prompted[-1], Message("user", "summarize"))

    def test_oversized_summary_fails(self) -> None:
        with self.assertRaises(ValueError):
            self.controller.reconstruct(system_prompt="sys", summary="x" * 40, steps=())


if __name__ == "__main__":
    unittest.main()
