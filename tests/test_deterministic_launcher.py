from __future__ import annotations

import json
from pathlib import Path
import subprocess
import unittest

from compactionrl.training_data import training_prompt_data_path


ROOT = Path(__file__).resolve().parents[1]


class DeterministicLauncherTests(unittest.TestCase):
    def test_pinned_slime_patch_has_valid_unified_diff_hunks(self) -> None:
        patch = (
            ROOT
            / "integrations"
            / "slime"
            / "patches"
            / "compactionrl_critic.patch"
        )
        completed = subprocess.run(
            ["git", "apply", "--numstat", str(patch)],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_source_identity_excludes_generated_install_metadata(self) -> None:
        modal_runner = (
            ROOT / "integrations" / "slime" / "modal_e2e.py"
        ).read_text(encoding="utf-8")
        self.assertIn(
            'excluded_parts = {"__pycache__", ".pytest_cache"}', modal_runner
        )
        self.assertIn('part.endswith((".egg-info", ".dist-info"))', modal_runner)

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

    def test_grammar_sft_uses_memory_safe_protocol_recipe(self) -> None:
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

    def test_rl_warmstart_resets_training_state_for_both_roles(self) -> None:
        launcher = (
            ROOT / "integrations" / "slime" / "run_qwen25_05b_8gpu.sh"
        ).read_text(encoding="utf-8")
        for contract in (
            "WARMSTART_DIR is mutually exclusive with LOAD_DIR/CRITIC_LOAD_DIR",
            '--load "${WARMSTART_DIR}"',
            "--no-load-optim",
            "--no-load-rng",
            "--finetune",
            "--start-rollout-id 0",
            '--actor-load "${WARMSTART_DIR}"',
            '--critic-load "${WARMSTART_DIR}"',
            '--ckpt-step "${WARMSTART_ITERATION}"',
        ):
            self.assertIn(contract, launcher)

    def test_ordered_plan_phase2_uses_train_only_data_and_plan_profile(self) -> None:
        modal_runner = (
            ROOT / "integrations" / "slime" / "modal_e2e.py"
        ).read_text(encoding="utf-8")
        self.assertIn('training_profile: str = "phase1"', modal_runner)
        self.assertIn('"ordered_plan_phase2"', modal_runner)
        self.assertEqual(
            training_prompt_data_path("ordered_plan_phase2"),
            "/workspace/compactionrl-repro/data/synthetic/"
            "ordered_plan_train.jsonl",
        )
        self.assertIn(
            'integrations/slime/compactionrl_plan_example.yaml',
            modal_runner,
        )

    def test_phase3_selects_fresh_data_and_explicit_batch_size(self) -> None:
        modal_runner = (
            ROOT / "integrations" / "slime" / "modal_e2e.py"
        ).read_text(encoding="utf-8")
        self.assertIn('"ordered_plan_phase3_reward_gated"', modal_runner)
        self.assertEqual(
            training_prompt_data_path("ordered_plan_phase3_reward_gated"),
            "/workspace/compactionrl-repro/data/synthetic_phase3/"
            "ordered_plan_train.jsonl",
        )
        self.assertIn("rollout_batch_size: int = 8", modal_runner)
        self.assertIn('"ROLLOUT_BATCH_SIZE": str(rollout_batch_size)', modal_runner)
        self.assertIn('"GLOBAL_BATCH_SIZE": str(rollout_batch_size)', modal_runner)

    def test_phase4_selects_fresh_reward_gated_data(self) -> None:
        modal_runner = (
            ROOT / "integrations" / "slime" / "modal_e2e.py"
        ).read_text(encoding="utf-8")
        self.assertIn('"ordered_plan_phase4_reward_gated"', modal_runner)
        self.assertEqual(
            training_prompt_data_path("ordered_plan_phase4_reward_gated"),
            "/workspace/compactionrl-repro/data/synthetic_phase4/"
            "ordered_plan_train.jsonl",
        )

    def test_phase5_selects_fresh_positive_advantage_profile(self) -> None:
        modal_runner = (
            ROOT / "integrations" / "slime" / "modal_e2e.py"
        ).read_text(encoding="utf-8")
        config = (
            ROOT
            / "integrations"
            / "slime"
            / "compactionrl_plan_example_positive_advantages.yaml"
        ).read_text(encoding="utf-8")
        self.assertIn('"ordered_plan_phase5_reward_gated"', modal_runner)
        self.assertIn('"ordered_plan_phase5_positive_advantages"', modal_runner)
        self.assertEqual(
            training_prompt_data_path("ordered_plan_phase5_positive_advantages"),
            "/workspace/compactionrl-repro/data/synthetic_phase5/"
            "ordered_plan_train.jsonl",
        )
        self.assertIn(
            "compactionrl_actor_positive_reward_advantages_only: true", config
        )
        self.assertIn(
            'command.append("--actor-positive-reward-advantages-only")',
            modal_runner,
        )

    def test_phase6_selects_scaled_fresh_positive_advantage_profiles(self) -> None:
        modal_runner = (
            ROOT / "integrations" / "slime" / "modal_e2e.py"
        ).read_text(encoding="utf-8")
        self.assertIn('"ordered_plan_phase6_reward_gated"', modal_runner)
        self.assertIn('"ordered_plan_phase6_positive_advantages"', modal_runner)
        self.assertEqual(
            training_prompt_data_path("ordered_plan_phase6_positive_advantages"),
            "/workspace/compactionrl-repro/data/synthetic_phase6/"
            "ordered_plan_train.jsonl",
        )
        self.assertIn(
            '"prompt_data_sha256": prompt_data_sha256.hexdigest()', modal_runner
        )

    def test_phase7_selects_fresh_scalar_fidelity_reward_profile(self) -> None:
        modal_runner = (
            ROOT / "integrations" / "slime" / "modal_e2e.py"
        ).read_text(encoding="utf-8")
        config = (
            ROOT
            / "integrations"
            / "slime"
            / "compactionrl_plan_example_fidelity_reward.yaml"
        ).read_text(encoding="utf-8")
        self.assertIn('"ordered_plan_phase7_reward_gated"', modal_runner)
        self.assertIn('"ordered_plan_phase7_fidelity_reward"', modal_runner)
        self.assertEqual(
            training_prompt_data_path("ordered_plan_phase7_fidelity_reward"),
            "/workspace/compactionrl-repro/data/synthetic_phase7/"
            "ordered_plan_train.jsonl",
        )
        self.assertIn(
            'compactionrl_summary_reward_mode: ordered_plan_fidelity', config
        )
        self.assertIn(
            'compactionrl_summary_reward_aggregation: minimum', config
        )

    def test_phase8_selects_dense_negative_reward_profile(self) -> None:
        modal_runner = (
            ROOT / "integrations" / "slime" / "modal_e2e.py"
        ).read_text(encoding="utf-8")
        config = (
            ROOT
            / "integrations"
            / "slime"
            / "compactionrl_plan_example_dense_failure_fidelity_reward.yaml"
        ).read_text(encoding="utf-8")
        self.assertIn('"ordered_plan_phase8_reward_gated"', modal_runner)
        self.assertIn(
            '"ordered_plan_phase8_dense_failure_fidelity"', modal_runner
        )
        self.assertEqual(
            training_prompt_data_path(
                "ordered_plan_phase8_dense_failure_fidelity"
            ),
            "/workspace/compactionrl-repro/data/synthetic_phase8/"
            "ordered_plan_train.jsonl",
        )
        self.assertIn(
            'compactionrl_summary_reward_mode: ordered_plan_dense_failure_fidelity',
            config,
        )
        self.assertIn(
            'compactionrl_actor_requires_positive_reward: true', config
        )

    def test_phase9_selects_dense_actor_routing_profiles(self) -> None:
        modal_runner = (
            ROOT / "integrations" / "slime" / "modal_e2e.py"
        ).read_text(encoding="utf-8")
        config = (
            ROOT
            / "integrations"
            / "slime"
            / "compactionrl_plan_example_dense_failure_positive_advantages.yaml"
        ).read_text(encoding="utf-8")
        patch = (
            ROOT
            / "integrations"
            / "slime"
            / "patches"
            / "compactionrl_critic.patch"
        ).read_text(encoding="utf-8")
        self.assertIn('"ordered_plan_phase9_dense_signed"', modal_runner)
        self.assertIn(
            '"ordered_plan_phase9_dense_positive_advantages"', modal_runner
        )
        self.assertEqual(
            training_prompt_data_path("ordered_plan_phase9_dense_signed"),
            "/workspace/compactionrl-repro/data/synthetic_phase9/"
            "ordered_plan_train.jsonl",
        )
        self.assertIn(
            "compactionrl_summary_reward_mode: ordered_plan_dense_failure_fidelity",
            config,
        )
        self.assertIn(
            "compactionrl_actor_positive_reward_advantages_only: true",
            config,
        )
        self.assertIn("compactionrl_actor_reward_threshold: 0.0", config)
        self.assertIn("compactionrl_actor_reward_threshold", patch)

    def test_phase10_selects_fresh_fidelity_threshold_profiles(self) -> None:
        modal_runner = (
            ROOT / "integrations" / "slime" / "modal_e2e.py"
        ).read_text(encoding="utf-8")
        config = (
            ROOT
            / "integrations"
            / "slime"
            / "compactionrl_plan_example_dense_failure_perfect_fidelity.yaml"
        ).read_text(encoding="utf-8")
        self.assertIn('"ordered_plan_phase10_any_success"', modal_runner)
        self.assertIn('"ordered_plan_phase10_perfect_fidelity"', modal_runner)
        self.assertEqual(
            training_prompt_data_path(
                "ordered_plan_phase10_perfect_fidelity"
            ),
            "/workspace/compactionrl-repro/data/synthetic_phase10/"
            "ordered_plan_train.jsonl",
        )
        self.assertIn("compactionrl_actor_reward_threshold: 0.999", config)
        self.assertIn('"actor_reward_threshold"', modal_runner)
        self.assertIn("actor_eligible_logical_rollouts", modal_runner)

    def test_phase11_summary_only_kl_is_masked_and_cost_bounded(self) -> None:
        modal_runner = (
            ROOT / "integrations" / "slime" / "modal_e2e.py"
        ).read_text(encoding="utf-8")
        config = (
            ROOT
            / "integrations"
            / "slime"
            / "compactionrl_plan_example_dense_failure_perfect_fidelity_summary_kl.yaml"
        ).read_text(encoding="utf-8")
        patch = (
            ROOT
            / "integrations"
            / "slime"
            / "patches"
            / "compactionrl_critic.patch"
        ).read_text(encoding="utf-8")
        self.assertIn('"ordered_plan_phase11_summary_kl"', modal_runner)
        self.assertEqual(
            training_prompt_data_path("ordered_plan_phase11_summary_kl"),
            "/workspace/compactionrl-repro/data/synthetic_phase10/"
            "ordered_plan_train.jsonl",
        )
        self.assertIn("compactionrl_summary_only_kl_loss: true", config)
        self.assertIn('batch["rollout_mask_sums"]', patch)
        self.assertIn('"compactionrl_kl_loss_masks"', patch)
        self.assertIn("mask.to(device=kl.device, non_blocking=True)", patch)
        self.assertIn("summary_kl_token_fraction", patch)
        self.assertIn(
            "summary_kl_token_fraction = summary_tokens.to(dtype=kl.dtype)",
            patch,
        )
        self.assertNotIn(
            "summary_tokens / torch.clamp_min(actor_tokens", patch
        )
        self.assertIn("timeout=max_run_seconds", modal_runner)
        self.assertIn("timeout=max_eval_seconds", modal_runner)
        self.assertIn('command.append("--summary-only-kl-loss")', modal_runner)
        self.assertIn('if mode == "compare-summary-kl":', modal_runner)
        self.assertIn(
            'scripts/audit_summary_kl_intervention.py', modal_runner
        )
        self.assertIn("def validate_phase11_training_budget(", modal_runner)
        self.assertIn("def validate_phase11_evaluation_budget(", modal_runner)
        self.assertIn("def is_phase11_candidate_evaluation(", modal_runner)
        self.assertIn("from compactionrl.phase11_budget import (", modal_runner)
        self.assertIn('source_root = str(REPRO_ROOT / "src")', modal_runner)
        self.assertIn(
            "before Modal can allocate the 4xA10 function", modal_runner
        )
        self.assertIn(
            "before the 2xA10 function is allocated", modal_runner
        )
        self.assertIn('mode == "phase11-stage2a"', modal_runner)
        self.assertIn("PHASE11_HISTORICAL_CONTROL_RUN_DIR", modal_runner)
        self.assertIn("audit_summary_kl_intervention.remote(", modal_runner)
        self.assertIn("finalize_phase11_stage2a_gate.remote(", modal_runner)
        self.assertIn("phase11_stage2a_gate.json", modal_runner)
        self.assertIn('if mode == "phase11-finalize-stage2a":', modal_runner)
        self.assertIn(
            "finalize_phase11_stage2a_gate_from_artifacts.remote(run_dir)",
            modal_runner,
        )
        self.assertIn('load("summary_kl_intervention_audit_12.json")', modal_runner)
        self.assertIn('mode == "phase11-stage2b"', modal_runner)
        self.assertIn("allow_base_contiguous_subset=True", modal_runner)
        self.assertIn("finalize_phase11_stage2b_gate.remote(", modal_runner)
        self.assertIn("phase11_stage2b_gate.json", modal_runner)
        self.assertIn("validate_phase11_stage2b_resume.remote(resume_run_dir)", modal_runner)
        self.assertIn('iterations == {"actor": 12, "critic": 12}', modal_runner)
        self.assertIn(
            '0 if mode == "phase11-stage2b" else critic_only_steps', modal_runner
        )
        gate_script = (
            ROOT / "scripts" / "audit_phase11_training_gate.py"
        ).read_text(encoding="utf-8")
        self.assertIn('"next_stage_authorized": False', gate_script)

    def test_phase13_summary_auxiliary_is_actor_only_and_cost_bounded(self) -> None:
        modal_runner = (
            ROOT / "integrations" / "slime" / "modal_e2e.py"
        ).read_text(encoding="utf-8")
        config = (
            ROOT
            / "integrations"
            / "slime"
            / "compactionrl_plan_example_dense_failure_perfect_fidelity_summary_aux.yaml"
        ).read_text(encoding="utf-8")
        patch = (
            ROOT
            / "integrations"
            / "slime"
            / "patches"
            / "compactionrl_critic.patch"
        ).read_text(encoding="utf-8")
        self.assertIn('"ordered_plan_phase13_summary_aux"', modal_runner)
        self.assertIn(
            "compactionrl_summary_fidelity_auxiliary_coefficient: 0.25",
            config,
        )
        self.assertIn(
            "compactionrl_actor_requires_positive_reward: false",
            config,
        )
        self.assertIn('+                "metadata"', patch)
        self.assertIn("def validate_phase13_training_budget(", modal_runner)
        self.assertIn(
            '"summary_fidelity_auxiliary_coefficient"',
            modal_runner,
        )

    def test_phase14_token_credit_is_actor_only_and_cost_bounded(self) -> None:
        modal_runner = (
            ROOT / "integrations" / "slime" / "modal_e2e.py"
        ).read_text(encoding="utf-8")
        config = (
            ROOT
            / "integrations"
            / "slime"
            / "compactionrl_plan_example_dense_failure_perfect_fidelity_token_credit.yaml"
        ).read_text(encoding="utf-8")
        self.assertIn('"ordered_plan_phase14_token_credit"', modal_runner)
        self.assertIn(
            "compactionrl_summary_token_credit_coefficient: 0.25",
            config,
        )
        self.assertIn(
            "compactionrl_summary_fidelity_auxiliary_coefficient: 0.0",
            config,
        )
        self.assertIn(
            "compactionrl_actor_requires_positive_reward: false",
            config,
        )
        self.assertIn("def validate_phase14_training_budget(", modal_runner)
        self.assertIn(
            '"summary_token_credit_coefficient"',
            modal_runner,
        )
        self.assertIn(
            '"--summary-token-credit-coefficient"',
            modal_runner,
        )
        patch = (
            ROOT
            / "integrations"
            / "slime"
            / "patches"
            / "compactionrl_critic.patch"
        ).read_text(encoding="utf-8")
        self.assertIn(
            '+                "compactionrl_summary_token_credit_offsets"',
            patch,
        )

    def test_phase15_reuses_token_credit_with_a_separate_single_attempt_gate(self) -> None:
        modal_runner = (
            ROOT / "integrations" / "slime" / "modal_e2e.py"
        ).read_text(encoding="utf-8")
        self.assertIn(
            '"ordered_plan_phase15_token_credit_closure"', modal_runner
        )
        self.assertIn("def validate_phase15_training_budget(", modal_runner)
        self.assertIn("phase14_profiles | phase15_profiles", modal_runner)

    def test_phase16_coverage_stop_design_is_bounded_and_single_attempt(self) -> None:
        config = (
            ROOT
            / "integrations"
            / "slime"
            / "compactionrl_plan_example_dense_failure_perfect_fidelity_coverage_stop.yaml"
        ).read_text(encoding="utf-8")
        protocol = json.loads(
            (
                ROOT / "configs" / "phase16_coverage_stop_credit.json"
            ).read_text(encoding="utf-8")
        )
        self.assertIn(
            "compactionrl_summary_token_credit_coefficient: 0.125",
            config,
        )
        self.assertIn(
            "compactionrl_post_coverage_tail_token_credit: -0.02",
            config,
        )
        self.assertIn(
            "compactionrl_maximum_post_coverage_tail_mass: 0.5",
            config,
        )
        self.assertEqual(protocol["cost_gate"]["maximum_attempts"], 1)
        self.assertEqual(protocol["cost_gate"]["maximum_gpu_minutes"], 32)
        self.assertFalse(protocol["cost_gate"]["modal_evaluation_authorized"])
        self.assertEqual(
            len(protocol["cost_gate"]["evaluation_attempt_history"]),
            1,
        )
        self.assertEqual(
            protocol["cost_gate"]["evaluation_authorization_scope"]["maximum_attempts"],
            1,
        )
        self.assertEqual(
            protocol["cost_gate"]["evaluation_authorization_scope"][
                "maximum_gpu_minutes"
            ],
            15,
        )
        modal_runner = (
            ROOT / "integrations" / "slime" / "modal_e2e.py"
        ).read_text(encoding="utf-8")
        self.assertIn('"ordered_plan_phase16_coverage_stop"', modal_runner)
        self.assertIn("def validate_phase16_training_budget(", modal_runner)
        self.assertIn("def validate_phase16_evaluation_budget(", modal_runner)
        self.assertIn(
            "profile_summary_token_credit_coefficient",
            modal_runner,
        )

    def test_phase17_causal_prefix_has_one_bounded_remediation_attempt(self) -> None:
        config = (
            ROOT
            / "integrations"
            / "slime"
            / "compactionrl_plan_example_dense_failure_perfect_fidelity_causal_prefix.yaml"
        ).read_text(encoding="utf-8")
        protocol = json.loads(
            (
                ROOT / "configs" / "phase17_causal_prefix_credit.json"
            ).read_text(encoding="utf-8")
        )
        self.assertIn(
            "compactionrl_negative_event_prefix_fraction: 0.75",
            config,
        )
        self.assertIn(
            "compactionrl_maximum_negative_event_prefix_tokens: 8",
            config,
        )
        self.assertIn("MILESTONES:|MILESTONE|ORDERED PLAN:|PLAN:", config)
        self.assertEqual(
            protocol["saved_rollout_counterfactual"]["marker_selected_events"],
            7,
        )
        self.assertTrue(protocol["cost_gate"]["modal_training_authorized"])
        self.assertEqual(
            len(protocol["cost_gate"]["training_attempt_history"]),
            1,
        )
        self.assertEqual(protocol["cost_gate"]["maximum_attempts"], 2)
        self.assertFalse(protocol["cost_gate"]["modal_evaluation_authorized"])
        modal_runner = (
            ROOT / "integrations" / "slime" / "modal_e2e.py"
        ).read_text(encoding="utf-8")
        self.assertIn('"ordered_plan_phase17_causal_prefix"', modal_runner)
        self.assertIn("def validate_phase17_training_budget(", modal_runner)
        self.assertIn("def validate_phase17_evaluation_budget(", modal_runner)
        self.assertEqual(
            training_prompt_data_path("ordered_plan_phase17_causal_prefix"),
            "/workspace/compactionrl-repro/data/synthetic_phase10/"
            "ordered_plan_train.jsonl",
        )

    def test_eval_can_select_namespaced_fresh_split(self) -> None:
        modal_runner = (
            ROOT / "integrations" / "slime" / "modal_e2e.py"
        ).read_text(encoding="utf-8")
        self.assertIn('dataset_name: str = "synthetic"', modal_runner)
        self.assertIn('data/{dataset_name}/{split}.jsonl', modal_runner)
        self.assertIn('"source_data_sha256"', modal_runner)

    def test_eval_trace_persists_summary_quality_next_to_trace(self) -> None:
        modal_runner = (
            ROOT / "integrations" / "slime" / "modal_e2e.py"
        ).read_text(encoding="utf-8")
        self.assertIn(
            'quality_path = f"{eval_dir}/summary_quality.json"', modal_runner
        )
        self.assertIn(
            '"/workspace/compactionrl-repro/scripts/analyze_summary_quality.py"',
            modal_runner,
        )
        self.assertIn(
            'raise RuntimeError("evaluation summary-quality analysis failed")',
            modal_runner,
        )
        self.assertIn('stdout=quality_log', modal_runner)
        self.assertIn('stdout=trace_log', modal_runner)
        self.assertIn('"micro_milestone_recall": quality[', modal_runner)

    def test_warmstarted_critic_head_is_zero_initialized(self) -> None:
        patch = (
            ROOT
            / "integrations"
            / "slime"
            / "patches"
            / "compactionrl_critic.patch"
        ).read_text(encoding="utf-8")
        role_renderer = (
            ROOT / "scripts" / "render_megatron_roles.py"
        ).read_text(encoding="utf-8")
        self.assertIn('getattr(args, "compactionrl_zero_init_critic_head", False)', patch)
        self.assertIn("output_layer.weight.data.zero_()", patch)
        self.assertIn('"compactionrl_zero_init_critic_head": True', role_renderer)

    def test_phase2_sparse_reward_gate_is_explicit_and_patched(self) -> None:
        patch = (
            ROOT
            / "integrations"
            / "slime"
            / "patches"
            / "compactionrl_critic.patch"
        ).read_text(encoding="utf-8")
        config = (
            ROOT
            / "integrations"
            / "slime"
            / "compactionrl_plan_example_reward_gated.yaml"
        ).read_text(encoding="utf-8")
        original_config = (
            ROOT / "integrations" / "slime" / "compactionrl_plan_example.yaml"
        ).read_text(encoding="utf-8")
        self.assertIn("compactionrl_actor_requires_positive_reward: true", config)
        self.assertNotIn("compactionrl_actor_requires_positive_reward", original_config)
        self.assertIn("actor_batch_has_positive_raw_reward", patch)
        self.assertIn('+                "raw_reward",', patch)
        self.assertIn(
            '-            for key in ["raw_reward", "total_lengths"]:', patch
        )
        self.assertIn('+            for key in ["total_lengths"]:', patch)
        self.assertIn("if actor_phase_enabled:", patch)
        self.assertIn(
            'getattr(args, "compactionrl_actor_requires_positive_reward", False)',
            patch,
        )

    def test_run_only_mode_and_trace_target_explicit_run(self) -> None:
        modal_runner = (
            ROOT / "integrations" / "slime" / "modal_e2e.py"
        ).read_text(encoding="utf-8")
        self.assertIn('"experiment-run-only",', modal_runner)
        self.assertIn('"phase11-stage2a",', modal_runner)
        self.assertIn('"phase11-stage2b",', modal_runner)
        self.assertIn("trace_one_batch.remote(run_dir=run_dir)", modal_runner)
        self.assertIn("rollout_id=audit_rollout_id", modal_runner)
        self.assertIn("final_actor_was_reward_gated", modal_runner)
        self.assertIn("actor_eligible_logical_rollouts", modal_runner)
        self.assertIn(
            "expect_actor_skipped=final_actor_was_reward_gated", modal_runner
        )
        self.assertIn("--expected-kl-loss-coefficient", modal_runner)
        self.assertIn("checkpoint_tag = hashlib.sha256", modal_runner)
        self.assertIn("_ckpt{checkpoint_tag}_", modal_runner)
        self.assertIn('if mode == "actor-advantage"', modal_runner)


if __name__ == "__main__":
    unittest.main()
