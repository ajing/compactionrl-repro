import importlib.util
import tempfile
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).parents[1] / "scripts" / "summarize_value_diagnostics.py"
SPEC = importlib.util.spec_from_file_location("summarize_value_diagnostics", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class ValueDiagnosticsTests(unittest.TestCase):
    def test_summarizes_critic_phases_and_actor_value_metrics(self):
        lines = []
        for step in range(6):
            lines.append(
                f"critic-step {step // 2}: {{'train/critic-value_loss': "
                f"{6 - step}.0, 'train/critic-grad_norm': {step + 1}.0, "
                "'train/critic-lr-pg_0': 3e-06, "
                f"'train/step': {step // 2}}}"
            )
        lines.append(
            "data.py:193 - rollout 2: "
            "{'rollout/rewards': 0.25, 'rollout/values': 0.1, "
            "'rollout/returns': 0.2, "
            "'rollout/compactionrl_boundary_value_gap_mean': 0.05, "
            "'rollout/compactionrl_boundary_value_gap_max': 0.1, "
            "'rollout/compactionrl_value_explained_variance': 0.4}"
        )
        lines.append(
            "model.py:909 - step 2: {'train/loss': -0.0985, "
            "'train/pg_loss': -0.1, 'train/pg_clipfrac': 0.0, "
            "'train/kl_loss': 0.03, "
            "'train/summary_kl_token_fraction': 0.2, "
            "'train/train_rollout_logprob_abs_diff': 0.02, "
            "'train/grad_norm': 2.5, 'train/lr-pg_0': 2e-06}"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.log"
            path.write_text("\n".join(lines), encoding="utf-8")
            result = MODULE.summarize_log(
                path,
                critic_only_steps=2,
                expected_kl_loss_coefficient=0.05,
            )

        self.assertEqual(result["critic_update_count"], 6)
        self.assertEqual(result["actor_diagnostic_count"], 1)
        self.assertEqual(result["actor_diagnostics"]["first"]["update"], 2)
        self.assertEqual(result["critic"]["warmup_mean_value_loss"], 4.5)
        self.assertEqual(result["critic"]["joint_mean_value_loss"], 1.5)
        self.assertEqual(result["critic"]["phase_split"], "train_step")
        self.assertEqual(result["critic"]["learning_rates"], [3e-6])
        self.assertEqual(result["critic"]["joint_max_grad_norm"], 6.0)
        self.assertEqual(result["actor_update_count"], 1)
        self.assertEqual(result["actor_training"]["max_grad_norm"], 2.5)
        self.assertEqual(result["actor_training"]["learning_rates"], [2e-6])
        self.assertEqual(result["actor_training"]["mean_kl_loss"], 0.03)
        self.assertEqual(result["actor_training"]["max_kl_loss"], 0.03)
        self.assertEqual(
            result["actor_training"]["mean_summary_kl_token_fraction"], 0.2
        )
        self.assertEqual(
            result["actor_training"]["min_summary_kl_token_fraction"], 0.2
        )
        self.assertEqual(
            result["actor_training"]["objective_parity"]["checked_updates"], 1
        )
        self.assertTrue(result["actor_training"]["objective_parity"]["passed"])
        self.assertAlmostEqual(
            result["actor_training"]["objective_parity"]["max_abs_residual"],
            0.0,
        )
        self.assertEqual(
            result["actor_diagnostics"]["means"][
                "compactionrl_value_explained_variance"
            ],
            0.4,
        )


if __name__ == "__main__":
    unittest.main()
