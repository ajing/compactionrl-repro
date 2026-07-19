from __future__ import annotations

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class DeterministicLauncherTests(unittest.TestCase):
    def test_training_determinism_matches_pinned_slime_recipe(self) -> None:
        launcher = (
            ROOT / "integrations" / "slime" / "run_qwen25_05b_8gpu.sh"
        ).read_text(encoding="utf-8")
        for contract in (
            'DETERMINISTIC_TRAINING="${DETERMINISTIC_TRAINING:-0}"',
            "MISC_ARGS+=(--deterministic-mode)",
            '"NCCL_ALGO": "Ring"',
            '"NVTE_ALLOW_NONDETERMINISTIC_ALGO": "0"',
            '"CUBLAS_WORKSPACE_CONFIG": ":4096:8"',
        ):
            self.assertIn(contract, launcher)

    def test_full_context_eval_is_explicit_and_disables_compaction(self) -> None:
        eval_launcher = (
            ROOT / "integrations" / "slime" / "run_qwen25_05b_eval.sh"
        ).read_text(encoding="utf-8")
        modal_runner = (
            ROOT / "integrations" / "slime" / "modal_e2e.py"
        ).read_text(encoding="utf-8")
        config = (
            ROOT / "integrations" / "slime" / "compactionrl_full_context.yaml"
        ).read_text(encoding="utf-8")
        self.assertIn(
            'EVAL_MAX_CONTEXT_LEN="${EVAL_MAX_CONTEXT_LEN:-1024}"',
            eval_launcher,
        )
        self.assertIn(
            '--rollout-max-context-len "${EVAL_MAX_CONTEXT_LEN}"',
            eval_launcher,
        )
        self.assertIn(
            'evaluation_profile = "fullctx4096" if full_context', modal_runner
        )
        self.assertIn(
            '"EVAL_MAX_CONTEXT_LEN": str(eval_max_context_len)', modal_runner
        )
        self.assertIn("compactionrl_context_budget: 4096", config)
        self.assertIn("compactionrl_max_compactions: 0", config)

    def test_grammar_sft_uses_memory_safe_terminal_only_recipe(self) -> None:
        launcher = (
            ROOT / "integrations" / "slime" / "run_qwen25_05b_sft.sh"
        ).read_text(encoding="utf-8")
        self.assertIn("slime.rollout.sft_rollout.generate_rollout", launcher)
        self.assertIn("--loss-type sft_loss", launcher)
        self.assertIn("--loss-mask-type qwen", launcher)
        self.assertIn("MAX_TOKENS_PER_GPU:-2048", launcher)
        self.assertIn("--recompute-granularity full", launcher)
        self.assertIn("PYTORCH_CUDA_ALLOC_CONF", launcher)
        modal_runner = (
            ROOT / "integrations" / "slime" / "modal_e2e.py"
        ).read_text(encoding="utf-8")
        self.assertIn('gpu="A100"', modal_runner)
        self.assertIn('"MAX_TOKENS_PER_GPU": "8192"', modal_runner)

    def test_eval_can_select_an_immutable_intermediate_checkpoint(self) -> None:
        modal_runner = (
            ROOT / "integrations" / "slime" / "modal_e2e.py"
        ).read_text(encoding="utf-8")
        self.assertIn("checkpoint_iteration: int = -1", modal_runner)
        self.assertIn('iteration_name = f"iter_{checkpoint_iteration:07d}"', modal_runner)
        self.assertIn("tempfile.mkdtemp", modal_runner)
        self.assertIn("os.symlink(iteration_dir", modal_runner)
        self.assertNotIn(
            'open(f"{checkpoint_source}/latest_checkpointed_iteration.txt", "w"',
            modal_runner,
        )


if __name__ == "__main__":
    unittest.main()
