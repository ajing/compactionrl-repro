from __future__ import annotations

import unittest

from scripts.summarize_sft_log import parse_metrics


def metric_line(step: int, loss: float) -> str:
    return (
        f"\x1b[36m(actor)\x1b[0m model.py:909 - step {step}: "
        + repr(
            {
                "train/loss": loss,
                "train/grad_norm": 2.0 + step,
                "train/lr-pg_0": 2e-6,
                "train/lr-pg_1": 2e-6,
                "train/global_batch_size": 8,
                "train/step": step,
            }
        )
    )


class SFTLogSummaryTests(unittest.TestCase):
    def test_extracts_contiguous_metric_series(self) -> None:
        payload = parse_metrics(
            "noise\n" + metric_line(0, 0.5) + "\n" + metric_line(1, 0.25),
            expected_updates=2,
        )
        self.assertEqual(payload["updates"], 2)
        self.assertEqual(payload["first"]["loss"], 0.5)
        self.assertEqual(payload["last"]["step"], 1)
        self.assertEqual(payload["min_loss"], 0.25)

    def test_rejects_missing_step(self) -> None:
        with self.assertRaisesRegex(ValueError, "not contiguous"):
            parse_metrics(metric_line(0, 0.5) + "\n" + metric_line(2, 0.25))

    def test_rejects_wrong_update_count(self) -> None:
        with self.assertRaisesRegex(ValueError, "expected 2"):
            parse_metrics(metric_line(0, 0.5), expected_updates=2)


if __name__ == "__main__":
    unittest.main()
