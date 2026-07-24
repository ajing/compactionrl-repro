from __future__ import annotations

import asyncio
from enum import Enum
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from integrations.slime.rollout import (
    action_instruction,
    build_plan_token_credit_vector,
    chronological_sample_index,
    deterministic_sampling_seed,
    extract_command,
    format_observation_turn,
    format_summary_turn,
    reconstruct_prompt_ids,
    strip_trailing_chat_end,
    validate_compact_samples,
    generate,
    sampling_params_for_generation,
)


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(range(1, len(str(text).split()) + 1))

    def decode(self, token_ids, skip_special_tokens=False):
        return " ".join(str(token) for token in token_ids)


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(character) for character in str(text)]

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        text = str(text)
        result = {"input_ids": self.encode(text)}
        if return_offsets_mapping:
            result["offset_mapping"] = [
                (index, index + 1) for index in range(len(text))
            ]
        return result

    def decode(
        self,
        token_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    ):
        return "".join(chr(token) for token in token_ids)


class FakeSample:
    class Status(Enum):
        PENDING = "pending"
        COMPLETED = "completed"
        TRUNCATED = "truncated"
        ABORTED = "aborted"

    def __init__(self):
        self.group_index = 0
        self.index = 5
        self.rollout_id = 5
        self.prompt = "Read records, then submit the requested JSON."
        self.tokens = []
        self.response = ""
        self.response_length = 0
        self.label = '{"access_code":"123456"}'
        self.reward = None
        self.loss_mask = None
        self.weight_versions = []
        self.rollout_log_probs = None
        self.rollout_top_p_token_ids = None
        self.rollout_top_p_token_offsets = None
        self.rollout_routed_experts = None
        self.remove_sample = False
        self.train_metadata = None
        self.status = self.Status.PENDING
        self.metadata = {
            "task_id": "fake-task",
            "events": [
                {
                    "event_id": 0,
                    "kind": "fact",
                    "relevant": True,
                    "text": "Authoritative fact: the required access_code is 123456. Preserve this exact value.",
                }
            ],
            "answer": {"access_code": "123456"},
        }

    def append_response_tokens(
        self,
        args=None,
        *,
        tokens=None,
        log_probs=None,
        trainable=True,
        meta_info=None,
        text=None,
        update_terminal_info=True,
    ):
        tokens = list(tokens or [])
        if self.loss_mask is None:
            self.loss_mask = []
        if self.rollout_log_probs is None:
            self.rollout_log_probs = []
        self.tokens.extend(tokens)
        self.response_length += len(tokens)
        self.loss_mask.extend([1 if trainable else 0] * len(tokens))
        self.rollout_log_probs.extend(list(log_probs or [0.0] * len(tokens)))
        if text:
            self.response += text


class SlimeRolloutTests(unittest.TestCase):
    def test_plan_token_credit_is_occurrence_local_and_length_normalized(self) -> None:
        tokenizer = CharacterTokenizer()
        summary = (
            "prepare-111 then migrate-222 then prepare-111 and verify-999"
        )
        credits, records = build_plan_token_credit_vector(
            tokenizer,
            summary,
            tokenizer.encode(summary),
            ("prepare-111", "migrate-222"),
        )
        self.assertEqual(
            [record["kind"] for record in records],
            ["supported", "supported", "repeated", "unsupported"],
        )
        occurrence_totals = [
            sum(credits[index] for index in record["token_positions"])
            for record in records
        ]
        for actual, expected in zip(
            occurrence_totals,
            [1.0, 1.0, -1.0, -1.0],
        ):
            self.assertAlmostEqual(actual, expected)
        self.assertAlmostEqual(sum(credits), 0.0)
        non_plan_positions = set(range(len(summary))) - {
            index
            for record in records
            for index in record["token_positions"]
        }
        self.assertTrue(all(credits[index] == 0.0 for index in non_plan_positions))

    def test_plan_token_credit_rejects_plan_token_decode_mismatch(self) -> None:
        tokenizer = CharacterTokenizer()
        with self.assertRaisesRegex(ValueError, "same plan-token occurrences"):
            build_plan_token_credit_vector(
                tokenizer,
                "prepare-111",
                [999],
                ("prepare-111",),
            )

    def test_plan_token_credit_uses_sampled_decode_not_retokenization(self) -> None:
        class NonIdempotentTokenizer:
            def encode(self, text, add_special_tokens=False):
                return [999]

            def decode(
                self,
                token_ids,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            ):
                return {(): "", (1,): "prepare-", (1, 2): "prepare-111"}[
                    tuple(token_ids)
                ]

        credits, records = build_plan_token_credit_vector(
            NonIdempotentTokenizer(),
            "prepare-111",
            [1, 2],
            ("prepare-111",),
        )
        self.assertEqual(credits, [0.5, 0.5])
        self.assertEqual(records[0]["token_positions"], [0, 1])

    def test_plan_token_credit_can_penalize_bounded_tail_after_full_coverage(self) -> None:
        tokenizer = CharacterTokenizer()
        summary = "prepare-111 migrate-222 and then verbose tail"
        credits, records = build_plan_token_credit_vector(
            tokenizer,
            summary,
            tokenizer.encode(summary),
            ("prepare-111", "migrate-222"),
            post_coverage_tail_token_credit=-0.02,
            maximum_post_coverage_tail_mass=0.1,
        )
        tail = records[-1]
        self.assertEqual(tail["kind"], "post_coverage_tail")
        self.assertEqual(len(tail["token_positions"]), 5)
        self.assertAlmostEqual(tail["total_raw_credit"], -0.1)
        self.assertTrue(
            all(credits[position] == -0.02 for position in tail["token_positions"])
        )

    def test_negative_event_credit_can_target_its_bounded_causal_prefix(self) -> None:
        tokenizer = CharacterTokenizer()
        summary = "prepare-111\nORDERED PLAN: prepare-111"
        credits, records = build_plan_token_credit_vector(
            tokenizer,
            summary,
            tokenizer.encode(summary),
            ("prepare-111",),
            negative_event_prefix_fraction=0.75,
            maximum_negative_event_prefix_tokens=8,
            negative_event_prefix_markers=("PLAN:",),
        )
        supported, repeated = records
        self.assertEqual(supported["kind"], "supported")
        self.assertEqual(repeated["kind"], "repeated")
        self.assertEqual(len(repeated["causal_prefix_token_positions"]), 8)
        self.assertAlmostEqual(
            sum(
                credits[position]
                for position in repeated["causal_prefix_token_positions"]
            ),
            -0.75,
        )
        self.assertAlmostEqual(
            sum(
                credits[position]
                for position in repeated["occurrence_token_positions"]
            ),
            -0.25,
        )
        self.assertAlmostEqual(
            sum(credits[position] for position in repeated["token_positions"]),
            -1.0,
        )
        prefix_text = "".join(
            summary[position]
            for position in repeated["causal_prefix_token_positions"]
        )
        self.assertIn("PLAN:", prefix_text)

    def test_negative_event_prefix_defaults_preserve_occurrence_local_credit(self) -> None:
        tokenizer = CharacterTokenizer()
        summary = "prepare-111 then prepare-111"
        credits, records = build_plan_token_credit_vector(
            tokenizer,
            summary,
            tokenizer.encode(summary),
            ("prepare-111",),
        )
        repeated = records[-1]
        self.assertEqual(repeated["causal_prefix_token_positions"], [])
        self.assertEqual(repeated["token_positions"], repeated["occurrence_token_positions"])
        self.assertTrue(
            all(
                credits[position] == 0.0
                for position in range(len("prepare-111"), len("prepare-111 then "))
            )
        )

    def test_negative_event_prefix_settings_are_bounded(self) -> None:
        tokenizer = CharacterTokenizer()
        with self.assertRaisesRegex(ValueError, "positive token cap"):
            build_plan_token_credit_vector(
                tokenizer,
                "prepare-111 then prepare-111",
                tokenizer.encode("prepare-111 then prepare-111"),
                ("prepare-111",),
                negative_event_prefix_fraction=0.5,
                negative_event_prefix_markers=("PLAN:",),
            )

    def test_negative_event_prefix_does_not_move_mass_without_marker(self) -> None:
        tokenizer = CharacterTokenizer()
        summary = "prepare-111, prepare-111"
        credits, records = build_plan_token_credit_vector(
            tokenizer,
            summary,
            tokenizer.encode(summary),
            ("prepare-111",),
            negative_event_prefix_fraction=0.75,
            maximum_negative_event_prefix_tokens=8,
            negative_event_prefix_markers=("ORDERED PLAN:", "MILESTONES:"),
        )
        repeated = records[-1]
        self.assertEqual(repeated["causal_prefix_token_positions"], [])
        self.assertEqual(repeated["causal_prefix_structural_marker"], None)
        self.assertAlmostEqual(
            sum(credits[position] for position in repeated["token_positions"]),
            -1.0,
        )

    def test_plan_token_credit_does_not_penalize_tail_before_full_coverage(self) -> None:
        tokenizer = CharacterTokenizer()
        summary = "prepare-111 and unfinished prose"
        credits, records = build_plan_token_credit_vector(
            tokenizer,
            summary,
            tokenizer.encode(summary),
            ("prepare-111", "migrate-222"),
            post_coverage_tail_token_credit=-0.02,
            maximum_post_coverage_tail_mass=0.1,
        )
        self.assertEqual([record["kind"] for record in records], ["supported"])
        self.assertAlmostEqual(sum(credits), 1.0)

    def test_plan_token_credit_rejects_positive_tail_bonus(self) -> None:
        tokenizer = CharacterTokenizer()
        with self.assertRaisesRegex(ValueError, "tail credit"):
            build_plan_token_credit_vector(
                tokenizer,
                "prepare-111",
                tokenizer.encode("prepare-111"),
                ("prepare-111",),
                post_coverage_tail_token_credit=0.01,
                maximum_post_coverage_tail_mass=0.1,
            )

    def test_request_sampling_seeds_are_stable_and_position_specific(self) -> None:
        params = {"temperature": 1.0, "sampling_seed": 42}
        action, action_record = sampling_params_for_generation(
            params,
            rollout_id=5,
            task_id="fake-task",
            generation_kind="action",
            generation_index=0,
        )
        repeated, repeated_record = sampling_params_for_generation(
            params,
            rollout_id=5,
            task_id="fake-task",
            generation_kind="action",
            generation_index=0,
        )
        summary, summary_record = sampling_params_for_generation(
            params,
            rollout_id=5,
            task_id="fake-task",
            generation_kind="summary",
            generation_index=0,
        )

        self.assertEqual(action, repeated)
        self.assertEqual(action_record, repeated_record)
        self.assertNotEqual(action["sampling_seed"], summary["sampling_seed"])
        self.assertEqual(params["sampling_seed"], 42)
        self.assertEqual(
            action["sampling_seed"],
            deterministic_sampling_seed(
                base_seed=42,
                rollout_id=5,
                task_id="fake-task",
                generation_kind="action",
                generation_index=0,
            ),
        )
        self.assertEqual(summary_record["generation_kind"], "summary")

    def test_action_instruction_scaffolds_protocol_without_leaking_answer(self) -> None:
        answer = {"access_code": "123456"}
        self.assertEqual(
            action_instruction("Audit record", answer),
            "Reply with exactly one line: next",
        )
        terminal = action_instruction("END. Return the requested JSON object now.", answer)
        self.assertIn('key(s) must be: "access_code"', terminal)
        self.assertIn("exactly one JSON object and no prefix", terminal)
        self.assertIn("Do not use a placeholder", terminal)
        self.assertNotIn("123456", terminal)

    def test_plan_schema_hint_is_explicit_without_leaking_answer(self) -> None:
        terminal = action_instruction(
            "END. Return the requested JSON object now.",
            {"plan": "prepare-11111>migrate-22222>verify-33333"},
            plan_schema_hint=True,
        )
        self.assertIn('{"plan":"FIRST>SECOND>THIRD"}', terminal)
        self.assertIn("exact milestone tokens in observed order", terminal)
        self.assertIn("Do not output audit_records", terminal)
        self.assertNotIn("prepare-11111", terminal)

    def test_plan_example_hint_uses_only_fixed_fake_values(self) -> None:
        terminal = action_instruction(
            "END. Return the requested JSON object now.",
            {"plan": "prepare-11111>migrate-22222>verify-33333"},
            plan_example_hint=True,
        )
        self.assertIn("prepare-12345>migrate-23456>verify-34567", terminal)
        self.assertIn("actual milestone values observed in this task", terminal)
        self.assertNotIn("prepare-11111", terminal)

    def test_observation_is_a_fresh_chat_turn(self) -> None:
        turn = format_observation_turn("Audit record", {"access_code": "123456"})
        self.assertTrue(turn.startswith("<|im_end|>\n<|im_start|>user\n"))
        self.assertTrue(turn.endswith("<|im_end|>\n<|im_start|>assistant\n"))
        self.assertIn("Reply with exactly one line: next", turn)
        self.assertNotIn("123456", turn)

    def test_summary_replaces_pending_action_with_fresh_user_request(self) -> None:
        turn = format_summary_turn("Audit record", "Preserve exact state.")
        self.assertTrue(turn.startswith("<|im_end|>\n<|im_start|>user\n"))
        self.assertIn("<summary_instruction>Preserve exact state.</summary_instruction>", turn)
        self.assertTrue(turn.endswith("<|im_start|>assistant\nMEMORY: "))

    def test_command_extraction_preserves_first_generated_command(self) -> None:
        self.assertEqual(extract_command("\nnext\nextra"), "next")
        self.assertEqual(extract_command("next<|im_end|>"), "next")
        self.assertEqual(
            extract_command('submit {"access_code":"123456"}'),
            '{"access_code":"123456"}',
        )

    def test_sampled_chat_end_is_removed_before_environment_turn(self) -> None:
        tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda token: 99)
        text, tokens, log_probs = strip_trailing_chat_end(
            tokenizer,
            "next<|im_end|>",
            [10, 99],
            [-0.1, -0.2],
        )
        self.assertEqual(text, "next")
        self.assertEqual(tokens, [10])
        self.assertEqual(log_probs, [-0.1])
        self.assertEqual(
            extract_command('```json\n{\n  "access_code": "123456"\n}\n```'),
            '{\n  "access_code": "123456"\n}',
        )

    def test_reconstruction_keeps_only_newest_fitting_atomic_steps(self) -> None:
        prompt, kept = reconstruct_prompt_ids(
            original_prompt_ids=[1, 2],
            resume_ids=[3, 4],
            atomic_steps=[[10, 11, 12], [20, 21, 22], [30, 31, 32]],
            keep_recent_steps=2,
            context_budget=8,
        )
        self.assertEqual(kept, 1)
        self.assertEqual(prompt, [1, 2, 3, 4, 30, 31, 32])

    def test_compact_sample_contract(self) -> None:
        rollout_id = 9
        samples = []
        for order, mask in enumerate(([1, 0], [1], [1, 0, 1])):
            samples.append(
                SimpleNamespace(
                    rollout_id=rollout_id,
                    index=chronological_sample_index(rollout_id, order),
                    reward=1.0,
                    response_length=len(mask),
                    loss_mask=list(mask),
                    rollout_log_probs=[-0.1] * len(mask),
                )
            )
        validate_compact_samples(samples)

    def test_copied_or_observation_only_segment_is_rejected(self) -> None:
        sample = SimpleNamespace(
            rollout_id=1,
            index=chronological_sample_index(1, 0),
            reward=0.0,
            response_length=2,
            loss_mask=[0, 0],
            rollout_log_probs=[0.0, 0.0],
        )
        with self.assertRaises(ValueError):
            validate_compact_samples([sample])

    def test_end_to_end_custom_generate_emits_compact_siblings(self) -> None:
        request_seeds = []
        responses = iter(
            [
                ("next", [101]),
                ("access_code=123456", [201, 202]),
                ("next", [102]),
                ('submit {"access_code":"123456"}', [103, 104]),
            ]
        )

        async def fake_post(url, payload):
            request_seeds.append(payload["sampling_params"].get("sampling_seed"))
            text, tokens = next(responses)
            return {
                "text": text,
                "meta_info": {
                    "finish_reason": {"type": "stop"},
                    "output_token_logprobs": [[-0.1, token] for token in tokens],
                },
            }

        class GenerateState:
            def __init__(self, args):
                self.tokenizer = FakeTokenizer()

        rollout_module = ModuleType("slime.rollout.sglang_rollout")
        rollout_module.GenerateState = GenerateState
        http_module = ModuleType("slime.utils.http_utils")
        http_module.post = fake_post
        modules = {
            "slime": ModuleType("slime"),
            "slime.rollout": ModuleType("slime.rollout"),
            "slime.rollout.sglang_rollout": rollout_module,
            "slime.utils": ModuleType("slime.utils"),
            "slime.utils.http_utils": http_module,
        }
        args = SimpleNamespace(
            partial_rollout=False,
            sglang_router_ip="127.0.0.1",
            sglang_router_port=30000,
            compactionrl_context_budget=80,
            compactionrl_trigger_threshold=75,
            compactionrl_keep_recent_steps=1,
            compactionrl_max_compactions=1,
            compactionrl_max_turns=4,
            compactionrl_action_max_new_tokens=4,
            compactionrl_summary_max_new_tokens=8,
            compactionrl_train_summaries=True,
            compactionrl_summary_instruction="Preserve the current state only.",
            compactionrl_resume_template="Resume from: {summary}",
        )

        with patch.dict(sys.modules, modules):
            samples = asyncio.run(
                generate(
                    args,
                    FakeSample(),
                    {"temperature": 1.0, "sampling_seed": 42},
                )
            )

        self.assertEqual(
            [sample.metadata["compactionrl_segment_kind"] for sample in samples],
            ["execution", "summary", "execution"],
        )
        self.assertEqual([sample.reward for sample in samples], [1.0, 1.0, 1.0])
        self.assertEqual(len({sample.rollout_id for sample in samples}), 1)
        self.assertTrue(all(sum(sample.loss_mask) > 0 for sample in samples))
        self.assertTrue(any(0 in sample.loss_mask for sample in (samples[0], samples[2])))
        self.assertTrue(all(value == 1 for value in samples[1].loss_mask))
        self.assertEqual(len(request_seeds), 4)
        self.assertEqual(len(set(request_seeds)), 4)
        seed_records = [
            record
            for generated_sample in samples
            for record in generated_sample.metadata["compactionrl_sampling_seeds"]
        ]
        self.assertEqual([record["seed"] for record in seed_records], request_seeds)
        self.assertTrue(
            all(
                generated_sample.metadata["compactionrl_deterministic_sampling"]
                for generated_sample in samples
            )
        )
        self.assertTrue(
            all(
                generated_sample.metadata["compactionrl_sampling_seed_base"] == 42
                for generated_sample in samples
            )
        )
        for sample in samples:
            self.assertEqual(sample.metadata["compactionrl_action_count"], 3)
            self.assertEqual(sample.metadata["compactionrl_invalid_command_count"], 0)
            self.assertEqual(sample.metadata["compactionrl_termination_reason"], "correct")
            self.assertFalse(sample.metadata["compactionrl_early_submit"])
            self.assertTrue(sample.metadata["compactionrl_end_observed"])
            self.assertEqual(sample.metadata["compactionrl_records_observed"], 1)

    def test_summary_loss_masked_keeps_critic_sibling_with_zero_actor_mask(self) -> None:
        responses = iter(
            [
                ("next", [101]),
                ("access_code=123456", [201, 202]),
                ("next", [102]),
                ('submit {"access_code":"123456"}', [103, 104]),
            ]
        )

        async def fake_post(url, payload):
            text, tokens = next(responses)
            return {
                "text": text,
                "meta_info": {
                    "finish_reason": {"type": "stop"},
                    "output_token_logprobs": [[-0.1, token] for token in tokens],
                },
            }

        class GenerateState:
            def __init__(self, args):
                self.tokenizer = FakeTokenizer()

        rollout_module = ModuleType("slime.rollout.sglang_rollout")
        rollout_module.GenerateState = GenerateState
        http_module = ModuleType("slime.utils.http_utils")
        http_module.post = fake_post
        modules = {
            "slime": ModuleType("slime"),
            "slime.rollout": ModuleType("slime.rollout"),
            "slime.rollout.sglang_rollout": rollout_module,
            "slime.utils": ModuleType("slime.utils"),
            "slime.utils.http_utils": http_module,
        }
        args = SimpleNamespace(
            partial_rollout=False,
            sglang_router_ip="127.0.0.1",
            sglang_router_port=30000,
            compactionrl_context_budget=80,
            compactionrl_trigger_threshold=75,
            compactionrl_keep_recent_steps=1,
            compactionrl_max_compactions=1,
            compactionrl_max_turns=4,
            compactionrl_action_max_new_tokens=4,
            compactionrl_summary_max_new_tokens=8,
            compactionrl_train_summaries=False,
            compactionrl_summary_instruction="Preserve the current state only.",
            compactionrl_resume_template="Resume from: {summary}",
        )

        with patch.dict(sys.modules, modules):
            samples = asyncio.run(generate(args, FakeSample(), {"temperature": 1.0}))

        self.assertEqual(
            [sample.metadata["compactionrl_segment_kind"] for sample in samples],
            ["execution", "summary", "execution"],
        )
        self.assertEqual(
            [sample.metadata["compactionrl_segment_order"] for sample in samples],
            [0, 1, 2],
        )
        self.assertTrue(all(sample.metadata["compactionrl_train_summaries"] is False for sample in samples))
        self.assertEqual(samples[1].loss_mask, [0, 0])
        self.assertTrue(samples[1].metadata["compactionrl_policy_loss_enabled"] is False)
        self.assertTrue(
            all(
                sample.metadata["compactionrl_deterministic_sampling"] is False
                for sample in samples
            )
        )
        self.assertGreater(sum(samples[0].loss_mask), 0)
        self.assertGreater(sum(samples[2].loss_mask), 0)

    def test_ordered_plan_fidelity_shapes_shared_terminal_reward(self) -> None:
        sample = FakeSample()
        sample.label = '{"plan":"prepare-11111"}'
        sample.metadata = {
            "task_id": "fake-plan-task",
            "task_type": "ordered_plan",
            "events": [
                {
                    "event_id": 0,
                    "kind": "milestone",
                    "relevant": True,
                    "text": (
                        "Required plan milestone 1: prepare-11111. "
                        "Preserve the milestone order."
                    ),
                }
            ],
            "answer": {"plan": "prepare-11111"},
            "relevant_event_indices": [0],
        }
        responses = iter(
            [
                ("next", [101]),
                ("prepare-11111 prepare-11111", [201, 202]),
                ("next", [102]),
                ('submit {"plan":"prepare-11111"}', [103, 104]),
            ]
        )

        async def fake_post(url, payload):
            text, tokens = next(responses)
            return {
                "text": text,
                "meta_info": {
                    "finish_reason": {"type": "stop"},
                    "output_token_logprobs": [[-0.1, token] for token in tokens],
                },
            }

        class GenerateState:
            def __init__(self, args):
                self.tokenizer = FakeTokenizer()

        rollout_module = ModuleType("slime.rollout.sglang_rollout")
        rollout_module.GenerateState = GenerateState
        http_module = ModuleType("slime.utils.http_utils")
        http_module.post = fake_post
        modules = {
            "slime": ModuleType("slime"),
            "slime.rollout": ModuleType("slime.rollout"),
            "slime.rollout.sglang_rollout": rollout_module,
            "slime.utils": ModuleType("slime.utils"),
            "slime.utils.http_utils": http_module,
        }
        args = SimpleNamespace(
            partial_rollout=False,
            sglang_router_ip="127.0.0.1",
            sglang_router_port=30000,
            compactionrl_context_budget=80,
            compactionrl_trigger_threshold=75,
            compactionrl_keep_recent_steps=1,
            compactionrl_max_compactions=1,
            compactionrl_max_turns=4,
            compactionrl_action_max_new_tokens=4,
            compactionrl_summary_max_new_tokens=8,
            compactionrl_train_summaries=True,
            compactionrl_summary_instruction="Preserve observed milestones once.",
            compactionrl_resume_template="Resume from: {summary}",
            compactionrl_summary_reward_mode="ordered_plan_fidelity",
            compactionrl_summary_reward_aggregation="minimum",
        )

        with patch.dict(sys.modules, modules):
            samples = asyncio.run(generate(args, sample, {"temperature": 1.0}))

        self.assertTrue(all(value == 2 / 3 for value in (row.reward for row in samples)))
        self.assertTrue(
            all(row.metadata["compactionrl_task_reward"] == 1.0 for row in samples)
        )
        self.assertTrue(
            all(
                row.metadata["compactionrl_summary_fidelity_multiplier"] == 2 / 3
                for row in samples
            )
        )
        record = samples[1].metadata["compactionrl_summary_fidelity"]
        self.assertEqual(record["preserved_tokens"], ("prepare-11111",))
        self.assertEqual(record["repeated_tokens"], ("prepare-11111",))
        self.assertEqual(record["invented_tokens"], ())
        self.assertEqual(
            samples[1].train_metadata["compactionrl_summary_fidelity_f1"],
            2 / 3,
        )

    def test_dense_failure_fidelity_assigns_negative_shared_return(self) -> None:
        sample = FakeSample()
        sample.label = '{"plan":"prepare-11111"}'
        sample.metadata = {
            "task_id": "fake-plan-task",
            "task_type": "ordered_plan",
            "events": [
                {
                    "event_id": 0,
                    "kind": "milestone",
                    "relevant": True,
                    "text": (
                        "Required plan milestone 1: prepare-11111. "
                        "Preserve the milestone order."
                    ),
                }
            ],
            "answer": {"plan": "prepare-11111"},
            "relevant_event_indices": [0],
        }
        responses = iter(
            [
                ("next", [101]),
                ("prepare-11111 prepare-11111", [201, 202]),
                ("next", [102]),
                ('submit {"plan":"prepare-99999"}', [103, 104]),
            ]
        )

        async def fake_post(url, payload):
            text, tokens = next(responses)
            return {
                "text": text,
                "meta_info": {
                    "finish_reason": {"type": "stop"},
                    "output_token_logprobs": [[-0.1, token] for token in tokens],
                },
            }

        class GenerateState:
            def __init__(self, args):
                self.tokenizer = FakeTokenizer()

        rollout_module = ModuleType("slime.rollout.sglang_rollout")
        rollout_module.GenerateState = GenerateState
        http_module = ModuleType("slime.utils.http_utils")
        http_module.post = fake_post
        modules = {
            "slime": ModuleType("slime"),
            "slime.rollout": ModuleType("slime.rollout"),
            "slime.rollout.sglang_rollout": rollout_module,
            "slime.utils": ModuleType("slime.utils"),
            "slime.utils.http_utils": http_module,
        }
        args = SimpleNamespace(
            partial_rollout=False,
            sglang_router_ip="127.0.0.1",
            sglang_router_port=30000,
            compactionrl_context_budget=80,
            compactionrl_trigger_threshold=75,
            compactionrl_keep_recent_steps=1,
            compactionrl_max_compactions=1,
            compactionrl_max_turns=4,
            compactionrl_action_max_new_tokens=4,
            compactionrl_summary_max_new_tokens=8,
            compactionrl_train_summaries=True,
            compactionrl_summary_instruction="Preserve observed milestones once.",
            compactionrl_resume_template="Resume from: {summary}",
            compactionrl_summary_reward_mode="ordered_plan_dense_failure_fidelity",
            compactionrl_summary_reward_aggregation="minimum",
        )

        with patch.dict(sys.modules, modules):
            samples = asyncio.run(generate(args, sample, {"temperature": 1.0}))

        for row in samples:
            self.assertAlmostEqual(row.reward, -1 / 3)
        self.assertTrue(
            all(row.metadata["compactionrl_task_reward"] == 0.0 for row in samples)
        )
        self.assertTrue(
            all(
                row.metadata["compactionrl_summary_fidelity_multiplier"] == 2 / 3
                for row in samples
            )
        )


if __name__ == "__main__":
    unittest.main()
