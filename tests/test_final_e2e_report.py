from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from scripts.build_final_e2e_report import collect_evidence, render_markdown


COMMIT = "a" * 40
SLIME_COMMIT = "b" * 40
RUN_ID = "20260717T120000Z_aaaaaaaaaaaa"


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def complete_tree(root: Path) -> Path:
    write_json(
        root / "results/long_horizon_memory_chain.json",
        {
            "claim_boundary": "Discrete algorithm demonstration, not an LLM benchmark",
            "config": {"horizon_steps": 96, "compaction_steps": [24, 48, 72], "seeds": [7, 17, 29]},
            "aggregate": {
                "joint_compaction_rl": {"mean_accuracy": 0.997, "min_accuracy": 0.996},
                "frozen_summary": {"mean_accuracy": 0.518},
            },
            "joint_minus_frozen_mean_delta": 0.479,
            "success_gate": {"passed": True},
        },
    )
    write_json(root / "results/modal/image_inspection.json", {"passed": True})
    write_json(
        root / "results/slime_compatibility.json",
        {"passed": True, "expected_commit": SLIME_COMMIT, "actual_commit": SLIME_COMMIT},
    )
    write_json(
        root / "results/modal/latest_run.json",
        {"run_id": RUN_ID, "source_commit": COMMIT},
    )
    run_dir = root / "results/modal/runs" / RUN_ID
    write_json(
        run_dir / "run_manifest.json",
        {
            "run_id": RUN_ID,
            "source_commit": COMMIT,
            "slime_commit": SLIME_COMMIT,
            "model": "Qwen/Qwen2.5-0.5B-Instruct",
            "gpu_inventory": [f"{index}, NVIDIA A10" for index in range(4)],
            "environment": {"TOTAL_GPUS": "4"},
        },
    )
    write_json(
        run_dir / "status.json",
        {
            "passed": True,
            "run_id": RUN_ID,
            "source_commit": COMMIT,
            "slime_commit": SLIME_COMMIT,
            "modal_task_id": "ta-test",
            "elapsed_seconds": 42.0,
            "completed_at": "2026-07-17T12:00:42+00:00",
        },
    )
    write_json(
        run_dir / "e2e_audit.json",
        {
            "passed": True,
            "summary": {
                "compact_logical_rollouts": 2,
                "trainable_samples": 16,
                "reward_sample_count": 16,
                "positive_reward_samples": 0,
                "mean_task_reward": 0.0,
                "audited_train_groups": 4,
                "max_advantage_error": 1e-7,
                "max_return_error": 2e-7,
                "actor_grad_norms": [0.8],
                "critic_grad_norms": [0.4],
                "checkpoint_file_count": 12,
            },
            "artifact_inventory": {
                "rollout_dump": {"path": "/results/rollout.pt", "size_bytes": 10, "sha256": "1" * 64},
                "train_dump": {"path": "/results/train.pt", "size_bytes": 20, "sha256": "2" * 64},
                "grad_norms": [
                    {"path": "/results/actor.pt", "size_bytes": 3, "sha256": "3" * 64},
                    {"path": "/results/critic.pt", "size_bytes": 3, "sha256": "4" * 64},
                ],
                "checkpoint_trackers": [
                    {"path": "/results/latest_checkpointed_iteration.txt", "size_bytes": 1, "sha256": "5" * 64}
                ],
                "checkpoint_tree": {"file_count": 12, "total_bytes": 1234},
            },
        },
    )
    (run_dir / "train.log").write_text("actorstep 0\n", encoding="utf-8")
    return run_dir


class FinalE2EReportTests(unittest.TestCase):
    def test_complete_evidence_builds_publication_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            complete_tree(root)
            report = collect_evidence(root)
            self.assertTrue(report["passed"])
            self.assertEqual(report["source_commit"], COMMIT)
            self.assertEqual(report["live_run"]["summary"]["compact_logical_rollouts"], 2)
            markdown = render_markdown(report)
            self.assertIn("**PASS.**", markdown)
            self.assertIn("does not reproduce GLM-5.2 benchmark gains", markdown)

    def test_missing_live_audit_blocks_publication(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir = complete_tree(root)
            (run_dir / "e2e_audit.json").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "required evidence is missing"):
                collect_evidence(root)

    def test_zero_actor_gradient_blocks_publication(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir = complete_tree(root)
            audit_path = run_dir / "e2e_audit.json"
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            audit["summary"]["actor_grad_norms"] = [0.0]
            write_json(audit_path, audit)
            with self.assertRaisesRegex(ValueError, "actor gradient was not positive"):
                collect_evidence(root)


if __name__ == "__main__":
    unittest.main()
