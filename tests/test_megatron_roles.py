from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest


MODULE_PATH = Path(__file__).parents[1] / "scripts" / "render_megatron_roles.py"
SPEC = importlib.util.spec_from_file_location("render_megatron_roles", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class MegatronRoleConfigTests(unittest.TestCase):
    def test_actor_and_critic_checkpoints_are_isolated(self) -> None:
        config = MODULE.role_config("/runs/checkpoints", "/runs/checkpoints/critic")
        by_role = {entry["role"]: entry["overrides"] for entry in config["megatron"]}
        self.assertEqual(by_role["actor"]["save"], "/runs/checkpoints")
        self.assertEqual(by_role["critic"]["save"], "/runs/checkpoints/critic")
        self.assertNotEqual(by_role["actor"]["save"], by_role["critic"]["save"])
        self.assertFalse(by_role["critic"]["use_kl_loss"])
        self.assertEqual(by_role["critic"]["kl_loss_coef"], 0.0)
        self.assertTrue(by_role["critic"]["compactionrl_zero_init_critic_head"])

    def test_shared_checkpoint_directory_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            MODULE.role_config("/same", "/same")

    def test_resume_loads_each_role_from_its_own_checkpoint(self) -> None:
        config = MODULE.role_config(
            "/new/actor",
            "/new/critic",
            "/old/actor",
            "/old/critic",
        )
        by_role = {entry["role"]: entry["overrides"] for entry in config["megatron"]}
        self.assertEqual(by_role["actor"]["load"], "/old/actor")
        self.assertEqual(by_role["critic"]["load"], "/old/critic")

    def test_partial_resume_pair_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            MODULE.role_config("/new/actor", "/new/critic", "/old/actor", None)

    def test_role_learning_rates_are_configurable(self) -> None:
        config = MODULE.role_config(
            "/new/actor",
            "/new/critic",
            actor_lr=7.5e-7,
            critic_lr=1.0e-6,
        )
        by_role = {entry["role"]: entry["overrides"] for entry in config["megatron"]}
        self.assertEqual(by_role["actor"]["lr"], 7.5e-7)
        self.assertEqual(by_role["critic"]["lr"], 1.0e-6)

    def test_nonpositive_role_learning_rate_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            MODULE.role_config("/new/actor", "/new/critic", critic_lr=0.0)


if __name__ == "__main__":
    unittest.main()
