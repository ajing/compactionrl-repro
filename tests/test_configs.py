from __future__ import annotations

import json
from pathlib import Path
import unittest


ROOT = Path(__file__).parents[1]


def load(name: str):
    with (ROOT / "configs" / name).open("r", encoding="utf-8") as handle:
        return json.load(handle)


class ConfigTests(unittest.TestCase):
    def test_reported_settings_are_transcribed(self) -> None:
        config = load("paper_reported.json")
        self.assertEqual(config["rollout"]["trigger_threshold"], 10_240)
        self.assertEqual(config["rollout"]["max_assistant_response_tokens"], 10_240)
        self.assertEqual(config["rollout"]["max_compactions"], 3)
        self.assertEqual(config["optimization"]["global_batch_size"], 128)
        self.assertEqual(config["optimization"]["critic_updates_per_actor_update"], 2)
        self.assertIsNone(config["optimization"]["gamma"])
        self.assertIsNone(config["optimization"]["ppo_clip"])

    def test_debug_hardware_and_batch_are_consistent(self) -> None:
        config = load("slime_8gpu_debug.json")
        hardware = config["hardware"]
        rollout = config["rollout"]
        optimization = config["optimization"]
        self.assertEqual(
            hardware["actor_gpus"] + hardware["critic_gpus"] + hardware["rollout_gpus"],
            hardware["total_gpus"],
        )
        self.assertEqual(rollout["trigger_threshold"], rollout["max_assistant_response_tokens"])
        self.assertEqual(rollout["samples_per_prompt"], 1)
        self.assertEqual(optimization["global_batch_size"], rollout["rollout_batch_size"])
        self.assertEqual(optimization["critic_updates_per_actor_update"], 2)
        self.assertEqual(hardware["actor_data_parallel_size"], 1)
        self.assertEqual(hardware["critic_data_parallel_size"], 1)
        self.assertEqual(hardware["tensor_parallel_size"], hardware["actor_gpus"])
        self.assertTrue(optimization["token_level_loss"])
        self.assertTrue(optimization["cross_trajectory_gae"])
        self.assertEqual(optimization["kl_loss_coefficient"], 0.0)
        self.assertEqual(optimization["kl_loss_type"], "k3")

    def test_experiment_matrix_has_primary_and_ablations(self) -> None:
        config = load("experiment_matrix.json")
        arm_ids = {arm["id"] for arm in config["arms"]}
        self.assertIn("F_compactionrl_full", arm_ids)
        self.assertIn("E_compaction_frozen_summary", arm_ids)
        self.assertIn("G_no_token_normalization", arm_ids)
        self.assertIn("H_no_cross_trajectory_gae", arm_ids)
        self.assertEqual(
            config["shared"]["effective_compacted_budget"],
            config["shared"]["peak_context"] * (config["shared"]["max_compactions"] + 1),
        )

    def test_phase3_dataset_is_fresh_balanced_and_sized_for_batch_24(self) -> None:
        config = load("simulation_phase3.json")
        dataset = config["dataset"]
        self.assertEqual(dataset["namespace"], "phase3")
        self.assertEqual(dataset["split_sizes"], {"train": 1440, "dev": 180, "test": 180})
        self.assertEqual(dataset["split_sizes"]["train"] // 3, 20 * 24)

    def test_phase5_dataset_and_actor_ablation_are_frozen(self) -> None:
        simulation = load("simulation_phase5.json")
        protocol = load("phase5_positive_advantages.json")
        manifest = json.loads(
            (ROOT / "data" / "synthetic_phase5" / "manifest.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(simulation["dataset"]["namespace"], "phase5")
        self.assertEqual(
            simulation["dataset"]["split_sizes"],
            {"train": 1440, "dev": 180, "test": 180},
        )
        self.assertEqual(
            protocol["dataset"]["ordered_plan_train_sha256"],
            manifest["ordered_plan_train"]["sha256"],
        )
        self.assertEqual(
            protocol["dataset"]["locked_test_sha256"],
            manifest["splits"]["test"]["sha256"],
        )
        arms = {arm["name"]: arm for arm in protocol["paired_arms"]}
        self.assertFalse(arms["batch_gate"]["actor_positive_reward_advantages_only"])
        self.assertTrue(
            arms["positive_advantages"][
                "actor_positive_reward_advantages_only"
            ]
        )

    def test_phase6_dataset_exactly_fills_scaled_schedule(self) -> None:
        simulation = load("simulation_phase6.json")
        protocol = load("phase6_scaled_positive_advantages.json")
        manifest = json.loads(
            (ROOT / "data" / "synthetic_phase6" / "manifest.json").read_text(
                encoding="utf-8"
            )
        )
        training = protocol["shared_training"]
        self.assertEqual(simulation["dataset"]["namespace"], "phase6")
        self.assertEqual(training["max_tokens_per_gpu"], 2048)
        self.assertEqual(len(protocol["infrastructure_amendments"]), 1)
        self.assertEqual(
            protocol["dataset"]["train_rows"],
            training["total_updates"] * training["rollout_batch_size"],
        )
        self.assertEqual(
            protocol["dataset"]["ordered_plan_train_sha256"],
            manifest["ordered_plan_train"]["sha256"],
        )
        self.assertEqual(
            protocol["dataset"]["locked_test_sha256"],
            manifest["splits"]["test"]["sha256"],
        )
        self.assertEqual(
            protocol["training_gate_per_arm"]["critic_optimizer_updates"],
            training["total_updates"] * training["critic_updates_per_batch"],
        )

    def test_phase7_fidelity_reward_and_fresh_data_are_frozen(self) -> None:
        simulation = load("simulation_phase7.json")
        protocol = load("phase7_fidelity_reward.json")
        manifest = json.loads(
            (ROOT / "data" / "synthetic_phase7" / "manifest.json").read_text(
                encoding="utf-8"
            )
        )
        training = protocol["shared_training"]
        self.assertEqual(simulation["dataset"]["namespace"], "phase7")
        self.assertEqual(
            protocol["dataset"]["train_rows"],
            training["total_updates"] * training["rollout_batch_size"],
        )
        self.assertEqual(
            protocol["dataset"]["ordered_plan_train_sha256"],
            manifest["ordered_plan_train"]["sha256"],
        )
        self.assertEqual(
            protocol["dataset"]["locked_test_sha256"],
            manifest["splits"]["test"]["sha256"],
        )
        arms = {arm["name"]: arm for arm in protocol["paired_arms"]}
        self.assertEqual(arms["batch_gate"]["summary_reward_mode"], "none")
        self.assertEqual(
            arms["fidelity_reward"]["summary_reward_mode"],
            "ordered_plan_fidelity",
        )
        self.assertEqual(
            arms["fidelity_reward"]["summary_reward_aggregation"], "minimum"
        )

    def test_phase8_dense_failure_reward_and_fresh_data_are_frozen(self) -> None:
        simulation = load("simulation_phase8.json")
        protocol = load("phase8_dense_failure_fidelity.json")
        manifest = json.loads(
            (ROOT / "data" / "synthetic_phase8" / "manifest.json").read_text(
                encoding="utf-8"
            )
        )
        training = protocol["shared_training"]
        self.assertEqual(simulation["dataset"]["namespace"], "phase8")
        self.assertEqual(
            protocol["dataset"]["train_rows"],
            training["total_updates"] * training["rollout_batch_size"],
        )
        self.assertEqual(
            protocol["dataset"]["ordered_plan_train_sha256"],
            manifest["ordered_plan_train"]["sha256"],
        )
        self.assertEqual(
            protocol["dataset"]["locked_test_sha256"],
            manifest["splits"]["test"]["sha256"],
        )
        arms = {arm["name"]: arm for arm in protocol["paired_arms"]}
        self.assertEqual(arms["batch_gate"]["summary_reward_mode"], "none")
        self.assertEqual(
            arms["fidelity_reward"]["summary_reward_mode"],
            "ordered_plan_dense_failure_fidelity",
        )
        self.assertEqual(
            protocol["reward_definition"]["range"], [-1.0, 1.0]
        )

    def test_phase9_keeps_dense_critic_and_changes_only_actor_routing(self) -> None:
        simulation = load("simulation_phase9.json")
        protocol = load("phase9_dense_actor_routing.json")
        manifest = json.loads(
            (ROOT / "data" / "synthetic_phase9" / "manifest.json").read_text(
                encoding="utf-8"
            )
        )
        training = protocol["shared_training"]
        self.assertEqual(simulation["dataset"]["namespace"], "phase9")
        self.assertEqual(
            protocol["dataset"]["train_rows"],
            training["total_updates"] * training["rollout_batch_size"],
        )
        self.assertEqual(
            protocol["dataset"]["ordered_plan_train_sha256"],
            manifest["ordered_plan_train"]["sha256"],
        )
        self.assertEqual(
            protocol["dataset"]["locked_test_sha256"],
            manifest["splits"]["test"]["sha256"],
        )
        arms = {arm["name"]: arm for arm in protocol["paired_arms"]}
        self.assertFalse(
            arms["batch_gate"]["actor_positive_reward_advantages_only"]
        )
        self.assertTrue(
            arms["positive_advantages"][
                "actor_positive_reward_advantages_only"
            ]
        )
        for arm in arms.values():
            self.assertEqual(
                arm["summary_reward_mode"],
                "ordered_plan_dense_failure_fidelity",
            )
            self.assertEqual(arm["summary_reward_aggregation"], "minimum")
        self.assertEqual(
            protocol["value_function_invariant"]["critic_optimizer_schedule"],
            "Two critic steps after every rollout batch in both arms.",
        )

    def test_phase10_changes_only_actor_admission_threshold(self) -> None:
        simulation = load("simulation_phase10.json")
        protocol = load("phase10_fidelity_admission.json")
        manifest = json.loads(
            (ROOT / "data" / "synthetic_phase10" / "manifest.json").read_text(
                encoding="utf-8"
            )
        )
        training = protocol["shared_training"]
        self.assertEqual(simulation["dataset"]["namespace"], "phase10")
        self.assertEqual(
            protocol["dataset"]["train_rows"],
            training["total_updates"] * training["rollout_batch_size"],
        )
        self.assertEqual(
            protocol["dataset"]["ordered_plan_train_sha256"],
            manifest["ordered_plan_train"]["sha256"],
        )
        self.assertEqual(
            protocol["dataset"]["locked_test_sha256"],
            manifest["splits"]["test"]["sha256"],
        )
        arms = {arm["name"]: arm for arm in protocol["paired_arms"]}
        self.assertEqual(arms["any_success"]["actor_reward_threshold"], 0.0)
        self.assertEqual(
            arms["perfect_fidelity"]["actor_reward_threshold"], 0.999
        )
        self.assertTrue(
            all(arm["actor_positive_reward_advantages_only"] for arm in arms.values())
        )

    def test_phase11_reuses_control_and_reserves_fresh_confirmation_data(self) -> None:
        simulation = load("simulation_phase11.json")
        protocol = load("phase11_summary_only_kl.json")
        phase10_manifest = json.loads(
            (ROOT / "data" / "synthetic_phase10" / "manifest.json").read_text(
                encoding="utf-8"
            )
        )
        phase11_manifest = json.loads(
            (ROOT / "data" / "synthetic_phase11" / "manifest.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(simulation["dataset"]["namespace"], "phase11")
        self.assertEqual(simulation["dataset"]["split_sizes"]["train"], 30)
        self.assertEqual(
            protocol["shared_training"]["ordered_plan_train_sha256"],
            phase10_manifest["ordered_plan_train"]["sha256"],
        )
        self.assertEqual(
            protocol["fresh_confirmation_dataset"]["dev_sha256"],
            phase11_manifest["splits"]["dev"]["sha256"],
        )
        self.assertEqual(
            protocol["fresh_confirmation_dataset"]["locked_test_sha256"],
            phase11_manifest["splits"]["test"]["sha256"],
        )
        self.assertFalse(protocol["cost_gate"]["modal_run_authorized"])
        self.assertIsNone(protocol["cost_gate"]["authorized_stage"])
        self.assertIsNone(protocol["cost_gate"]["authorization_scope"])
        self.assertFalse(protocol["cost_gate"]["modal_evaluation_authorized"])
        self.assertIsNone(protocol["cost_gate"]["authorized_evaluation_stage"])
        self.assertIsNone(protocol["cost_gate"]["evaluation_authorization_scope"])
        current_evaluation_authorization = protocol["cost_gate"][
            "matched_control_evaluation_authorization_scope"
        ]
        self.assertEqual(
            current_evaluation_authorization["checkpoint_run_dir"],
            protocol["historical_matched_control"]["run_dir"],
        )
        self.assertTrue(current_evaluation_authorization["evaluation_authorized"])
        evaluation_authorization = protocol["cost_gate"][
            "dev_screen_authorization_scope"
        ]
        self.assertTrue(evaluation_authorization["evaluation_authorized"])
        self.assertEqual(
            evaluation_authorization["maximum_evaluation_gpu_minutes"], 20
        )
        consumed_authorization = protocol["cost_gate"][
            "stage2b_authorization_scope"
        ]
        self.assertTrue(consumed_authorization["continuation_authorized"])
        self.assertFalse(consumed_authorization["evaluation_authorized"])
        self.assertEqual(consumed_authorization["maximum_stage_attempts"], 1)
        authorization = protocol["cost_gate"]["stage2a_authorization_scope"]
        self.assertEqual(authorization["maximum_training_gpu_minutes"], 160)
        self.assertEqual(authorization["maximum_stage_attempts"], 1)
        self.assertFalse(authorization["continuation_authorized"])
        self.assertFalse(authorization["evaluation_authorized"])
        preflight_authorization = protocol["cost_gate"][
            "preflight_authorization_scope"
        ]
        self.assertEqual(preflight_authorization["maximum_training_gpu_minutes"], 80)
        self.assertFalse(preflight_authorization["full_training_authorized"])
        self.assertEqual(
            preflight_authorization["retry_training_subprocess_cap_seconds"], 810
        )
        attempt = protocol["cost_gate"]["attempt_history"][0]
        self.assertEqual(attempt["returncode"], 1)
        self.assertEqual(attempt["completed_actor_updates"], 0)
        self.assertLess(attempt["training_gpu_minutes_upper_bound"], 80)
        retry = protocol["cost_gate"]["attempt_history"][1]
        self.assertEqual(retry["returncode"], 0)
        self.assertEqual(retry["completed_actor_updates"], 1)
        self.assertTrue(retry["runtime_e2e_audit_passed"])
        self.assertEqual(
            protocol["status"],
            "complete_exploratory_dev_gate_failed",
        )
        self.assertEqual(protocol["preflight_result"]["status"], "passed")
        self.assertFalse(protocol["preflight_result"]["full_training_authorized"])
        evidence = json.loads(
            (ROOT / protocol["preflight_result"]["summary"]).read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(evidence["status"], "passed")
        self.assertLess(
            evidence["cost"]["cumulative_training_gpu_minutes_upper_bound"],
            evidence["cost"]["authorized_training_gpu_minutes"],
        )
        self.assertTrue(
            evidence["historical_control_prefix_audit"]["all_trajectories_match"]
        )
        self.assertIsNone(protocol["cost_gate"]["next_authorization_request"])
        evaluation_attempts = protocol["cost_gate"]["evaluation_attempt_history"]
        self.assertEqual(len(evaluation_attempts), 2)
        self.assertFalse(evaluation_attempts[0]["completed"])
        self.assertTrue(evaluation_attempts[1]["completed"])
        self.assertFalse(evaluation_attempts[1]["dev_gate_passed"])
        self.assertEqual(protocol["stage2a_result"]["status"], "passed")
        self.assertTrue(
            protocol["stage2a_result"]["strict_update12_tensor_audit_passed"]
        )
        self.assertEqual(protocol["stage2b_result"]["status"], "passed")
        self.assertEqual(
            protocol["stage2b_result"]["total_actor_optimizer_updates"], 19
        )
        self.assertEqual(
            protocol["stage2b_result"]["total_critic_optimizer_updates"], 72
        )
        self.assertFalse(protocol["stage2b_result"]["evaluation_authorized"])
        dev_result = protocol["exploratory_phase10_dev_result"]
        self.assertEqual(dev_result["status"], "failed")
        self.assertEqual(dev_result["exact_matches"], 54)
        self.assertFalse(dev_result["fresh_phase11_dev_authorized"])
        self.assertFalse(dev_result["locked_test_authorized"])
        matched_result = protocol["matched_no_kl_control_postmortem_result"]
        self.assertEqual(matched_result["status"], "completed")
        self.assertEqual(matched_result["control_exact_matches"], 50)
        self.assertEqual(matched_result["candidate_exact_matches"], 54)
        self.assertLess(
            matched_result["candidate_invented_plan_token_rate"],
            matched_result["control_invented_plan_token_rate"],
        )
        self.assertLess(
            matched_result["candidate_repeated_plan_token_rate"],
            matched_result["control_repeated_plan_token_rate"],
        )
        dev_gate = json.loads(
            (ROOT / dev_result["gate_artifact"]).read_text(encoding="utf-8")
        )
        self.assertFalse(dev_gate["passed"])
        self.assertIn(
            "maximum_invented_plan_token_rate", dev_gate["failed_checks"]
        )
        self.assertIn(
            "maximum_repeated_plan_token_rate", dev_gate["failed_checks"]
        )
        stage2b_attempts = protocol["cost_gate"]["stage2b_attempt_history"]
        self.assertEqual(len(stage2b_attempts), 1)
        self.assertTrue(stage2b_attempts[0]["stage2b_gate_passed"])
        self.assertFalse(stage2b_attempts[0]["evaluation_started"])
        stages = {
            stage["name"]: stage for stage in protocol["cost_gate"]["stages"]
        }
        self.assertEqual(
            stages["resume_candidate_to_update35"][
                "training_subprocess_cap_seconds"
            ],
            3600,
        )
        preflight = protocol["cost_gate"]["stages"][1]
        self.assertEqual(preflight["training_subprocess_cap_seconds"], 1200)
        self.assertIn("batch size 48", preflight["schedule"])
        self.assertEqual(
            protocol["value_function_invariant"]["summary_only_kl_effect_on_value"],
            "none",
        )
        self.assertEqual(protocol["candidate"]["kl_loss_coefficient"], 0.01)
        self.assertIn(
            "Original full actor rollout_mask_sums",
            protocol["candidate"]["kl_denominator"],
        )


if __name__ == "__main__":
    unittest.main()
