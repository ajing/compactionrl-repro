from __future__ import annotations

import json
from pathlib import Path
import unittest

from compactionrl.simulation import (
    SimulationConfig,
    SyntheticMemoryEnv,
    dataset_statistics,
    generate_dataset,
    generate_row,
    run_oracle,
)


ROOT = Path(__file__).parents[1]


def load_config() -> SimulationConfig:
    with (ROOT / "configs" / "simulation.json").open("r", encoding="utf-8") as handle:
        return SimulationConfig.from_mapping(json.load(handle))


class SimulationTests(unittest.TestCase):
    def test_generation_is_deterministic(self) -> None:
        config = load_config()
        first = generate_row(config, "train", 3, "early_fact")
        second = generate_row(config, "train", 3, "early_fact")
        self.assertEqual(first, second)

    def test_namespace_changes_ids_without_reusing_old_split_ids(self) -> None:
        raw = json.loads((ROOT / "configs" / "simulation.json").read_text())
        raw["dataset"]["namespace"] = "phase3"
        namespaced = SimulationConfig.from_mapping(raw)
        row = generate_row(namespaced, "dev", 2, "latest_update")
        self.assertEqual(row["metadata"]["task_id"], "sim-phase3-dev-00002-latest_update")

    def test_invalid_namespace_is_rejected(self) -> None:
        raw = json.loads((ROOT / "configs" / "simulation.json").read_text())
        raw["dataset"]["namespace"] = "../phase3"
        with self.assertRaisesRegex(ValueError, "namespace"):
            SimulationConfig.from_mapping(raw)

    def test_oracle_and_wrong_answer(self) -> None:
        row = generate_row(load_config(), "dev", 2, "latest_update")
        oracle = run_oracle(row)
        self.assertTrue(oracle.done)
        self.assertEqual(oracle.reward, 1.0)

        env = SyntheticMemoryEnv(row)
        env.reset()
        for _ in row["metadata"]["events"]:
            env.step("next")
        env.step("next")
        wrong = env.step('{"wrong":"value"}')
        self.assertTrue(wrong.done)
        self.assertEqual(wrong.reward, 0.0)
        self.assertEqual(wrong.reason, "wrong_answer")

    def test_early_submit_is_rejected(self) -> None:
        row = generate_row(load_config(), "test", 1, "ordered_plan")
        env = SyntheticMemoryEnv(row)
        env.reset()
        result = env.step(f"submit {row['label']}")
        self.assertEqual(result.reason, "early_submit")
        self.assertEqual(result.reward, 0.0)

    def test_submission_requires_observing_end(self) -> None:
        row = generate_row(load_config(), "test", 2, "early_fact")
        env = SyntheticMemoryEnv(row)
        env.reset()
        for _ in row["metadata"]["events"]:
            env.step("next")
        result = env.step(row["label"])
        self.assertEqual(result.reason, "early_submit")
        self.assertEqual(result.reward, 0.0)

    def test_splits_do_not_leak_and_recent_tail_is_insufficient(self) -> None:
        dataset = generate_dataset(load_config())
        ids = set()
        for split, rows in dataset.items():
            self.assertTrue(rows, split)
            for row in rows:
                task_id = row["metadata"]["task_id"]
                self.assertNotIn(task_id, ids)
                ids.add(task_id)
                self.assertGreater(
                    row["metadata"]["events_after_last_relevant"],
                    row["metadata"]["recommended_compaction"]["keep_recent_steps"],
                )

    def test_statistics_are_balanced(self) -> None:
        train = generate_dataset(load_config())["train"]
        stats = dataset_statistics(train)
        self.assertEqual(stats["rows"], 240)
        self.assertEqual(stats["task_type_counts"], {"early_fact": 80, "latest_update": 80, "ordered_plan": 80})
        self.assertEqual(stats["required_state_outside_recent_tail_fraction"], 1.0)

    def test_phase_one_curriculum_keeps_long_horizon_single_state_tasks(self) -> None:
        train = generate_dataset(load_config())["train"]
        curriculum = [
            row
            for row in train
            if row["metadata"]["task_type"] != "ordered_plan"
            and len(row["metadata"]["events"]) <= 14
        ]
        self.assertEqual(len(curriculum), 77)
        self.assertEqual(
            {row["metadata"]["task_type"] for row in curriculum},
            {"early_fact", "latest_update"},
        )
        self.assertTrue(all(row["metadata"]["events_after_last_relevant"] > 2 for row in curriculum))
        self.assertTrue(all(12 <= len(row["metadata"]["events"]) <= 14 for row in curriculum))

    def test_prompt_separates_action_and_summary_modes(self) -> None:
        row = generate_row(load_config(), "train", 0, "early_fact")
        self.assertIn("For <action_instruction>", row["prompt"])
        self.assertIn("For <summary_instruction>", row["prompt"])
        self.assertIn("never reply with next", row["prompt"])


if __name__ == "__main__":
    unittest.main()
