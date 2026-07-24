"""slime-native compact rollout for the synthetic memory environment.

Configure with::

    --custom-generate-function-path integrations.slime.rollout.generate

The function returns chronological ``list[Sample]`` siblings. Execution and
summary generations are separate training samples with a shared ``rollout_id``
and terminal verifier reward. Copied summaries and recent-tail tokens are
prompt-side context in later siblings and therefore never receive loss twice.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import zlib
from typing import Any, Callable, Iterable, Sequence

from compactionrl.rewards import (
    aggregate_summary_fidelity,
    classify_plan_token_occurrences,
    observed_ordered_plan_milestones,
    plan_summary_fidelity,
    shape_dense_failure_fidelity_reward,
    shape_terminal_reward,
)
from compactionrl.simulation import SyntheticMemoryEnv


SEGMENT_INDEX_STRIDE = 1000
SGLANG_SAMPLING_SEED_MODULUS = 2**31 - 1


def extract_command(text: str) -> str:
    """Extract one console command without rewriting model-generated tokens."""
    stripped = text.replace("<|im_end|>", "").strip()
    json_start = stripped.find("{")
    if json_start >= 0:
        try:
            _, json_end = json.JSONDecoder().raw_decode(stripped[json_start:])
        except json.JSONDecodeError:
            pass
        else:
            return stripped[json_start : json_start + json_end]
    for line in stripped.splitlines():
        command = line.strip()
        if command:
            return command
    return stripped


def strip_trailing_chat_end(tokenizer, text, tokens, log_probs):
    """Drop a sampled Qwen turn terminator before adding our environment turn."""
    if not hasattr(tokenizer, "convert_tokens_to_ids"):
        return text, list(tokens), list(log_probs)
    chat_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    clean_tokens = list(tokens)
    clean_log_probs = list(log_probs)
    while clean_tokens and clean_tokens[-1] == chat_end_id:
        clean_tokens.pop()
        clean_log_probs.pop()
    clean_text = text
    while clean_text.rstrip().endswith("<|im_end|>"):
        clean_text = clean_text.rstrip()[: -len("<|im_end|>")]
    return clean_text, clean_tokens, clean_log_probs


def logical_rollout_id(sample) -> int:
    if sample.rollout_id is not None:
        return int(sample.rollout_id)
    if sample.index is not None:
        return int(sample.index)
    task_id = str((sample.metadata or {}).get("task_id", "missing-task-id"))
    return zlib.crc32(task_id.encode("utf-8"))


def chronological_sample_index(rollout_id: int, segment_order: int) -> int:
    if segment_order < 0 or segment_order >= SEGMENT_INDEX_STRIDE:
        raise ValueError("segment order is outside the reserved index stride")
    return rollout_id * SEGMENT_INDEX_STRIDE + segment_order


def deterministic_sampling_seed(
    *,
    base_seed: int,
    rollout_id: int,
    task_id: str,
    generation_kind: str,
    generation_index: int,
) -> int:
    """Derive a stable SGLang seed for one logical generation request.

    slime supplies ``sampling_seed`` only when deterministic inference is
    enabled. CompactRL performs several sequential generation requests inside
    one logical sample, so reusing that seed would restart the same random
    stream at every action and summary. This derivation keeps corresponding
    requests aligned across experiment arms while assigning distinct streams
    to different tasks and trajectory positions.
    """
    if base_seed < 0 or rollout_id < 0 or generation_index < 0:
        raise ValueError("sampling seed inputs must be non-negative")
    if not generation_kind:
        raise ValueError("generation_kind cannot be empty")
    identity = json.dumps(
        [base_seed, rollout_id, task_id, generation_kind, generation_index],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(identity).digest()
    return int.from_bytes(digest[:8], "big") % SGLANG_SAMPLING_SEED_MODULUS


def sampling_params_for_generation(
    sampling_params: dict[str, Any],
    *,
    rollout_id: int,
    task_id: str,
    generation_kind: str,
    generation_index: int,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Return request-local params and an auditable deterministic-seed record."""
    params = dict(sampling_params)
    raw_base_seed = params.get("sampling_seed")
    if raw_base_seed is None:
        return params, None
    base_seed = int(raw_base_seed)
    seed = deterministic_sampling_seed(
        base_seed=base_seed,
        rollout_id=rollout_id,
        task_id=task_id,
        generation_kind=generation_kind,
        generation_index=generation_index,
    )
    params["sampling_seed"] = seed
    return params, {
        "base_seed": base_seed,
        "generation_kind": generation_kind,
        "generation_index": generation_index,
        "seed": seed,
    }


def reconstruct_prompt_ids(
    *,
    original_prompt_ids: Sequence[int],
    resume_ids: Sequence[int],
    atomic_steps: Sequence[Sequence[int]],
    keep_recent_steps: int,
    context_budget: int,
) -> tuple[list[int], int]:
    """Build original goal + compacted state + the newest fitting atomic tail."""
    if keep_recent_steps < 0:
        raise ValueError("keep_recent_steps cannot be negative")
    prefix = list(original_prompt_ids) + list(resume_ids)
    if len(prefix) > context_budget:
        raise ValueError("original prompt and generated summary exceed context budget")
    maximum = min(keep_recent_steps, len(atomic_steps))
    for keep in range(maximum, -1, -1):
        tail = [token for step in atomic_steps[len(atomic_steps) - keep :] for token in step]
        candidate = prefix + tail
        if len(candidate) <= context_budget:
            return candidate, keep
    raise AssertionError("the prefix-only fit check makes this unreachable")


def validate_compact_samples(samples: Sequence[Any]) -> None:
    if not samples:
        raise ValueError("compact rollout produced no training segments")
    rollout_ids = {sample.rollout_id for sample in samples}
    if None in rollout_ids or len(rollout_ids) != 1:
        raise ValueError("all compact siblings must share one non-null rollout_id")
    sample_indices = [int(sample.index) for sample in samples]
    if sample_indices != sorted(sample_indices) or len(set(sample_indices)) != len(sample_indices):
        raise ValueError("compact sibling Sample.index values must encode chronological order")
    rewards = {float(sample.reward) for sample in samples}
    if len(rewards) != 1:
        raise ValueError("all compact siblings must share the terminal task reward")
    for sample in samples:
        if sample.response_length != len(sample.loss_mask or []):
            raise ValueError("response_length and loss_mask are misaligned")
        if sample.response_length != len(sample.rollout_log_probs or []):
            raise ValueError("response_length and behavior log-probabilities are misaligned")
        if sum(sample.loss_mask or []) <= 0:
            metadata = getattr(sample, "metadata", None) or {}
            clean_masked_summary = (
                metadata.get("compactionrl_segment_kind") == "summary"
                and metadata.get("compactionrl_train_summaries") is False
            )
            if not clean_masked_summary:
                raise ValueError("every actor-enabled compact sibling needs a sampled policy token")


def _encode_prompt(tokenizer, prompt) -> list[int]:
    if isinstance(prompt, list):
        return list(
            tokenizer.apply_chat_template(
                prompt,
                tokenize=True,
                add_generation_prompt=True,
            )
        )
    return list(tokenizer.encode(str(prompt), add_special_tokens=False))


def _encode_text(tokenizer, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False))


def build_plan_token_credit_vector(
    tokenizer,
    summary_text: str,
    summary_tokens: Sequence[int],
    observed_milestones: Sequence[str],
    *,
    post_coverage_tail_token_credit: float = 0.0,
    maximum_post_coverage_tail_mass: float = 0.0,
    negative_event_prefix_fraction: float = 0.0,
    maximum_negative_event_prefix_tokens: int = 0,
    negative_event_prefix_markers: Sequence[str] = (),
) -> tuple[list[float], list[dict[str, Any]]]:
    """Map occurrence-local plan credit onto the sampled BPE tokens.

    Each supported, repeated, or unsupported occurrence has total raw credit
    ``+1``, ``-1``, or ``-1`` respectively. Credit is divided over the BPE
    tokens overlapping that occurrence, so tokenizer fragmentation cannot
    change an occurrence's total weight. An optional bounded per-token penalty
    can cover otherwise-uncredited prose after all observed milestones appear.
    Negative occurrence mass can optionally be redistributed onto the bounded
    causal prefix immediately preceding that occurrence. This keeps each
    event's total credit at ``-1`` while targeting the decision that initiated
    a repeated or unsupported structure rather than only corrupting its plan
    token.
    """

    sampled = list(summary_tokens)
    decode_kwargs = {
        "skip_special_tokens": False,
        "clean_up_tokenization_spaces": False,
    }
    decoded_text = tokenizer.decode(sampled, **decode_kwargs)
    api_occurrences = classify_plan_token_occurrences(
        summary_text,
        observed_milestones,
    )
    decoded_occurrences = classify_plan_token_occurrences(
        decoded_text,
        observed_milestones,
    )
    if [
        (occurrence.token, occurrence.kind)
        for occurrence in api_occurrences
    ] != [
        (occurrence.token, occurrence.kind)
        for occurrence in decoded_occurrences
    ]:
        raise ValueError(
            "summary token-credit alignment requires API text and sampled-token "
            "decode to contain the same plan-token occurrences"
        )

    prefix_lengths = [
        len(tokenizer.decode(sampled[:end], **decode_kwargs))
        for end in range(len(sampled) + 1)
    ]
    if prefix_lengths[0] != 0 or prefix_lengths[-1] != len(decoded_text):
        raise ValueError("summary sampled-token prefix decoding is inconsistent")
    if any(right < left for left, right in zip(prefix_lengths, prefix_lengths[1:])):
        raise ValueError("summary sampled-token decode boundaries are not monotonic")
    offsets = list(zip(prefix_lengths, prefix_lengths[1:]))

    credits = [0.0] * len(sampled)
    records = []
    sign = {"supported": 1.0, "repeated": -1.0, "unsupported": -1.0}
    prefix_fraction = float(negative_event_prefix_fraction)
    prefix_token_cap = int(maximum_negative_event_prefix_tokens)
    if (
        not math.isfinite(prefix_fraction)
        or not 0.0 <= prefix_fraction <= 1.0
        or prefix_token_cap < 0
        or prefix_token_cap != maximum_negative_event_prefix_tokens
    ):
        raise ValueError(
            "negative-event prefix fraction must be finite/in [0, 1] and "
            "its token cap must be a non-negative integer"
        )
    if prefix_fraction > 0.0 and prefix_token_cap == 0:
        raise ValueError(
            "negative-event prefix redistribution requires a positive token cap"
        )
    prefix_markers = tuple(
        str(marker).strip().upper()
        for marker in negative_event_prefix_markers
        if str(marker).strip()
    )
    if prefix_fraction > 0.0 and not prefix_markers:
        raise ValueError(
            "negative-event prefix redistribution requires structural markers"
        )

    previous_occurrence_end = 0
    for occurrence in decoded_occurrences:
        token_positions = [
            index
            for index, (start, end) in enumerate(offsets)
            if end > occurrence.start and start < occurrence.end
        ]
        if not token_positions:
            raise ValueError(
                f"plan-token occurrence has no tokenizer overlap: {occurrence.token!r}"
            )
        prefix_positions = []
        applied_prefix_fraction = 0.0
        if occurrence.kind in {"repeated", "unsupported"} and prefix_fraction > 0.0:
            candidate_prefix_positions = [
                index
                for index, (start, end) in enumerate(offsets)
                if (
                    start >= previous_occurrence_end
                    and end <= occurrence.start
                    and credits[index] == 0.0
                )
            ][-prefix_token_cap:]
            candidate_prefix_text = (
                decoded_text[
                    offsets[candidate_prefix_positions[0]][0] : occurrence.start
                ]
                if candidate_prefix_positions
                else ""
            )
            structural_marker = next(
                (
                    marker
                    for marker in prefix_markers
                    if marker in candidate_prefix_text.upper()
                ),
                None,
            )
            if structural_marker:
                prefix_positions = candidate_prefix_positions
                applied_prefix_fraction = prefix_fraction
        else:
            structural_marker = None

        occurrence_mass = sign[occurrence.kind] * (1.0 - applied_prefix_fraction)
        token_credit = occurrence_mass / len(token_positions)
        for index in token_positions:
            if credits[index] != 0.0:
                raise ValueError("plan-token occurrences overlap after tokenization")
            credits[index] = token_credit
        if prefix_positions:
            prefix_credit = (
                sign[occurrence.kind]
                * applied_prefix_fraction
                / len(prefix_positions)
            )
            for index in prefix_positions:
                if credits[index] != 0.0:
                    raise ValueError(
                        "negative-event causal prefix overlaps prior token credit"
                    )
                credits[index] = prefix_credit
        credited_positions = [*prefix_positions, *token_positions]
        records.append(
            {
                **occurrence.as_dict(),
                "token_positions": credited_positions,
                "occurrence_token_positions": token_positions,
                "causal_prefix_token_positions": prefix_positions,
                "negative_event_prefix_fraction": applied_prefix_fraction,
                "causal_prefix_structural_marker": structural_marker,
                "total_raw_credit": sign[occurrence.kind],
            }
        )
        previous_occurrence_end = occurrence.end
    tail_credit = float(post_coverage_tail_token_credit)
    tail_mass_cap = float(maximum_post_coverage_tail_mass)
    if (
        not math.isfinite(tail_credit)
        or tail_credit > 0.0
        or not math.isfinite(tail_mass_cap)
        or tail_mass_cap < 0.0
    ):
        raise ValueError(
            "post-coverage tail credit must be finite/non-positive and its "
            "maximum mass must be finite/non-negative"
        )
    supported = [
        occurrence
        for occurrence in decoded_occurrences
        if occurrence.kind == "supported"
    ]
    complete_coverage = bool(observed_milestones) and len(supported) == len(
        set(observed_milestones)
    )
    if tail_credit < 0.0 and tail_mass_cap > 0.0 and complete_coverage:
        coverage_end = max(occurrence.end for occurrence in supported)
        maximum_tokens = int(tail_mass_cap / abs(tail_credit) + 1e-12)
        tail_positions = [
            index
            for index, (start, _end) in enumerate(offsets)
            if start >= coverage_end and credits[index] == 0.0
        ][:maximum_tokens]
        for index in tail_positions:
            credits[index] = tail_credit
        if tail_positions:
            records.append(
                {
                    "kind": "post_coverage_tail",
                    "token_positions": tail_positions,
                    "per_token_raw_credit": tail_credit,
                    "total_raw_credit": tail_credit * len(tail_positions),
                    "coverage_end": coverage_end,
                }
            )
    return credits, records


def _new_segment(
    base_sample,
    *,
    prompt_ids: Sequence[int],
    tokenizer,
    rollout_id: int,
    segment_order: int,
    segment_kind: str,
):
    segment = copy.copy(base_sample)
    segment.prompt = tokenizer.decode(list(prompt_ids), skip_special_tokens=False)
    segment.tokens = list(prompt_ids)
    segment.response = ""
    segment.response_length = 0
    segment.loss_mask = []
    segment.rollout_log_probs = []
    segment.rollout_top_p_token_ids = None
    segment.rollout_top_p_token_offsets = None
    segment.rollout_routed_experts = None
    segment.weight_versions = []
    segment.reward = None
    segment.remove_sample = False
    segment.rollout_id = rollout_id
    segment.index = chronological_sample_index(rollout_id, segment_order)
    segment.metadata = dict(base_sample.metadata or {})
    segment.metadata.update(
        {
            "compactionrl_segment_order": segment_order,
            "compactionrl_segment_kind": segment_kind,
            "compactionrl_original_index": base_sample.index,
        }
    )
    segment.train_metadata = {
        "compactionrl_segment_order": segment_order,
        "compactionrl_segment_kind": segment_kind,
    }
    segment.status = type(base_sample).Status.PENDING
    return segment


async def _sample_tokens(
    *,
    post: Callable,
    url: str,
    input_ids: Sequence[int],
    sampling_params: dict[str, Any],
    max_new_tokens: int,
    stop: Iterable[str] | None = None,
) -> tuple[str, list[int], list[float], dict[str, Any]]:
    params = dict(sampling_params)
    params["max_new_tokens"] = max(1, int(max_new_tokens))
    if stop:
        existing = params.get("stop") or []
        if isinstance(existing, str):
            existing = [existing]
        params["stop"] = list(dict.fromkeys([*existing, *stop]))
    output = await post(
        url,
        {
            "input_ids": list(input_ids),
            "sampling_params": params,
            "return_logprob": True,
        },
    )
    meta = output["meta_info"]
    token_logprobs = meta.get("output_token_logprobs")
    if token_logprobs is None:
        raise RuntimeError("CompactionRL rollout requires SGLang output token log-probabilities")
    tokens = [int(item[1]) for item in token_logprobs]
    log_probs = [float(item[0]) for item in token_logprobs]
    return str(output["text"]), tokens, log_probs, meta


def _append_generated(segment, args, text, tokens, log_probs, meta) -> None:
    segment.append_response_tokens(
        args,
        tokens=tokens,
        log_probs=log_probs,
        trainable=True,
        meta_info=meta,
        text=text,
        update_terminal_info=False,
    )


def action_instruction(
    observation: str,
    answer: dict[str, Any],
    *,
    plan_schema_hint: bool = False,
    plan_example_hint: bool = False,
) -> str:
    """Return protocol scaffolding without leaking the remembered answer."""
    if observation.startswith("END."):
        keys = ", ".join(json.dumps(key) for key in answer)
        if plan_example_hint and set(answer) == {"plan"}:
            return (
                "Copy only the three tagged milestone values, in order. Example: if "
                "milestone 1 is prepare-12345, milestone 2 is migrate-23456, and "
                "milestone 3 is verify-34567, reply exactly "
                "{\"plan\":\"prepare-12345>migrate-23456>verify-34567\"}. "
                "Now do the same with the actual milestone values observed in this task. "
                "Return one minified JSON object with only the plan key."
            )
        if plan_schema_hint and set(answer) == {"plan"}:
            return (
                'Reply with exactly one minified JSON object in this schema: '
                '{"plan":"FIRST>SECOND>THIRD"}. Replace FIRST, SECOND, and THIRD '
                "with the three exact milestone tokens in observed order. "
                "Do not output audit_records, an array, Markdown, or any other key."
            )
        return (
            "Reply with exactly one JSON object and no prefix or explanation. "
            f"Its only key(s) must be: {keys}. Fill every value with the exact authoritative "
            "state retained from earlier records. Do not use a placeholder."
        )
    return "Reply with exactly one line: next"


def format_observation_turn(
    observation: str,
    answer: dict[str, Any],
    *,
    plan_schema_hint: bool = False,
    plan_example_hint: bool = False,
) -> str:
    """Close the Qwen assistant turn and open a fresh user/assistant turn."""
    instruction = action_instruction(
        observation,
        answer,
        plan_schema_hint=plan_schema_hint,
        plan_example_hint=plan_example_hint,
    )
    return (
        "<|im_end|>\n<|im_start|>user\n"
        f"<environment>{observation}</environment>\n"
        f"<action_instruction>{instruction}</action_instruction>"
        "<|im_end|>\n<|im_start|>assistant\n"
    )


def format_summary_turn(observation: str, instruction: str) -> str:
    """Replace the pending action with a summary request and decode-mode prefix.

    ``MEMORY:`` is fixed non-trainable scaffolding. It carries no task value;
    it prevents a small policy from continuing the repeated ``next`` pattern.
    """
    return (
        "<|im_end|>\n<|im_start|>user\n"
        f"<environment>{observation}</environment>\n"
        f"<summary_instruction>{instruction}</summary_instruction>"
        "<|im_end|>\n<|im_start|>assistant\nMEMORY: "
    )


def _append_observation(
    segment,
    args,
    tokenizer,
    observation: str,
    answer: dict[str, Any],
    *,
    plan_schema_hint: bool = False,
    plan_example_hint: bool = False,
) -> list[int]:
    text = format_observation_turn(
        observation,
        answer,
        plan_schema_hint=plan_schema_hint,
        plan_example_hint=plan_example_hint,
    )
    tokens = _encode_text(tokenizer, text)
    segment.append_response_tokens(
        args,
        tokens=tokens,
        trainable=False,
        text=text,
        update_terminal_info=False,
    )
    return tokens


def _environment_from_sample(sample) -> SyntheticMemoryEnv:
    metadata = dict(sample.metadata or {})
    if "events" not in metadata or "answer" not in metadata:
        raise ValueError("synthetic slime rows require metadata.events and metadata.answer")
    row = {
        "prompt": sample.prompt,
        "label": sample.label,
        "metadata": metadata,
    }
    return SyntheticMemoryEnv(row)


async def generate(args, sample, sampling_params, evaluation=False):
    """Run one environment trajectory and return slime training siblings."""
    if args.partial_rollout:
        raise ValueError("CompactionRL compact rollouts do not support slime partial_rollout")

    # Imports stay local so the framework-neutral package remains dependency-free.
    from slime.rollout.sglang_rollout import GenerateState
    from slime.utils.http_utils import post

    state = GenerateState(args)
    tokenizer = state.tokenizer
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
    context_budget = int(args.compactionrl_context_budget)
    trigger_threshold = int(args.compactionrl_trigger_threshold)
    keep_recent = int(args.compactionrl_keep_recent_steps)
    max_compactions = int(args.compactionrl_max_compactions)
    max_turns = int(args.compactionrl_max_turns)
    action_cap = int(args.compactionrl_action_max_new_tokens)
    summary_cap = int(args.compactionrl_summary_max_new_tokens)
    train_summaries = bool(getattr(args, "compactionrl_train_summaries", True))
    plan_schema_hint = bool(getattr(args, "compactionrl_plan_schema_hint", False))
    plan_example_hint = bool(getattr(args, "compactionrl_plan_example_hint", False))
    summary_reward_mode = str(
        getattr(args, "compactionrl_summary_reward_mode", "none")
    )
    summary_reward_aggregation = str(
        getattr(args, "compactionrl_summary_reward_aggregation", "minimum")
    )
    summary_token_credit_coefficient = float(
        getattr(args, "compactionrl_summary_token_credit_coefficient", 0.0)
    )
    post_coverage_tail_token_credit = float(
        getattr(args, "compactionrl_post_coverage_tail_token_credit", 0.0)
    )
    maximum_post_coverage_tail_mass = float(
        getattr(args, "compactionrl_maximum_post_coverage_tail_mass", 0.0)
    )
    negative_event_prefix_fraction = float(
        getattr(args, "compactionrl_negative_event_prefix_fraction", 0.0)
    )
    maximum_negative_event_prefix_tokens = int(
        getattr(args, "compactionrl_maximum_negative_event_prefix_tokens", 0)
    )
    negative_event_prefix_markers = tuple(
        marker.strip()
        for marker in str(
            getattr(args, "compactionrl_negative_event_prefix_markers", "")
        ).split("|")
        if marker.strip()
    )
    if (
        not 0.0 <= summary_token_credit_coefficient
        or summary_token_credit_coefficient == float("inf")
    ):
        raise ValueError(
            "CompactionRL summary token-credit coefficient must be finite "
            "and non-negative"
        )
    if (
        not math.isfinite(post_coverage_tail_token_credit)
        or post_coverage_tail_token_credit > 0.0
        or not math.isfinite(maximum_post_coverage_tail_mass)
        or maximum_post_coverage_tail_mass < 0.0
    ):
        raise ValueError(
            "CompactionRL post-coverage tail credit must be finite/non-positive "
            "and its maximum mass finite/non-negative"
        )
    if (
        summary_token_credit_coefficient == 0.0
        and (
            post_coverage_tail_token_credit != 0.0
            or maximum_post_coverage_tail_mass != 0.0
        )
    ):
        raise ValueError(
            "CompactionRL post-coverage tail credit requires token credit"
        )
    if (
        not math.isfinite(negative_event_prefix_fraction)
        or not 0.0 <= negative_event_prefix_fraction <= 1.0
        or maximum_negative_event_prefix_tokens < 0
    ):
        raise ValueError(
            "CompactionRL negative-event prefix fraction must be finite/in "
            "[0, 1] and its token cap non-negative"
        )
    if negative_event_prefix_fraction > 0.0 and (
        summary_token_credit_coefficient == 0.0
        or maximum_negative_event_prefix_tokens == 0
        or not negative_event_prefix_markers
    ):
        raise ValueError(
            "CompactionRL negative-event prefix credit requires token credit, "
            "a positive token cap, and structural markers"
        )

    if not 0 < trigger_threshold < context_budget:
        raise ValueError("CompactionRL trigger threshold must be inside the context budget")
    if action_cap >= trigger_threshold:
        raise ValueError("action cap must be smaller than trigger threshold to avoid overflow")
    fidelity_reward_modes = {
        "ordered_plan_fidelity",
        "ordered_plan_dense_failure_fidelity",
    }
    if summary_reward_mode not in {"none", *fidelity_reward_modes}:
        raise ValueError(
            "CompactionRL summary reward mode must be none, "
            "ordered_plan_fidelity, or ordered_plan_dense_failure_fidelity"
        )
    if summary_reward_aggregation not in {"minimum", "mean"}:
        raise ValueError(
            "CompactionRL summary reward aggregation must be minimum or mean"
        )

    rollout_id = logical_rollout_id(sample)
    task_id = str((sample.metadata or {}).get("task_id", "missing-task-id"))
    deterministic_sampling = sampling_params.get("sampling_seed") is not None
    sampling_seed_base = (
        int(sampling_params["sampling_seed"]) if deterministic_sampling else None
    )
    original_prompt_ids = _encode_prompt(tokenizer, sample.prompt)
    environment = _environment_from_sample(sample)
    environment.reset()
    atomic_steps: list[list[int]] = []
    segments = []
    segment_order = 0
    compactions_used = 0
    final_reward = 0.0
    action_count = 0
    invalid_command_count = 0
    termination_reason = "max_turns"
    summary_fidelity_records: list[dict[str, Any]] = []
    current = _new_segment(
        sample,
        prompt_ids=original_prompt_ids,
        tokenizer=tokenizer,
        rollout_id=rollout_id,
        segment_order=segment_order,
        segment_kind="execution",
    )

    for turn_index in range(max_turns):
        available = context_budget - len(current.tokens)
        if available <= 0:
            current.status = type(sample).Status.TRUNCATED
            termination_reason = "context_exhausted"
            break
        action_sampling_params, action_seed_record = sampling_params_for_generation(
            sampling_params,
            rollout_id=rollout_id,
            task_id=task_id,
            generation_kind="action",
            generation_index=turn_index,
        )
        text, action_tokens, action_log_probs, meta = await _sample_tokens(
            post=post,
            url=url,
            input_ids=current.tokens,
            sampling_params=action_sampling_params,
            max_new_tokens=min(action_cap, available),
            stop=None if environment.end_observed else ("\n",),
        )
        if action_seed_record is not None:
            current.metadata.setdefault("compactionrl_sampling_seeds", []).append(
                action_seed_record
            )
        text, action_tokens, action_log_probs = strip_trailing_chat_end(
            tokenizer,
            text,
            action_tokens,
            action_log_probs,
        )
        if not action_tokens:
            current.status = type(sample).Status.TRUNCATED
            termination_reason = "empty_generation"
            break
        if meta.get("finish_reason", {}).get("type") == "abort":
            current.status = type(sample).Status.ABORTED
            termination_reason = "generation_aborted"
            break
        if not action_tokens:
            current.status = type(sample).Status.TRUNCATED
            break
        _append_generated(current, args, text, action_tokens, action_log_probs, meta)

        result = environment.step(extract_command(text))
        action_count += 1
        invalid_command_count += int(result.reason == "invalid_command")
        termination_reason = str(result.reason)
        observation_tokens = _append_observation(
            current,
            args,
            tokenizer,
            result.observation,
            environment.answer,
            plan_schema_hint=plan_schema_hint,
            plan_example_hint=plan_example_hint,
        )
        atomic_steps.append(list(action_tokens) + observation_tokens)
        if result.done:
            final_reward = float(result.reward)
            current.status = type(sample).Status.COMPLETED
            break

        remaining = context_budget - len(current.tokens)
        should_compact = (
            remaining < trigger_threshold
            and compactions_used < max_compactions
            and turn_index + 1 < max_turns
        )
        if not should_compact:
            continue

        current.status = type(sample).Status.COMPLETED
        segments.append(current)
        segment_order += 1
        answer_keys = ", ".join(json.dumps(key) for key in environment.answer)
        summary_instruction = (
            str(args.compactionrl_summary_instruction)
            + f" The only answer key(s) are: {answer_keys}. You have observed "
            + f"{environment.cursor} records. Preserve exact authoritative values seen so far. "
            + "For an incomplete ordered plan, preserve only observed milestones in order. "
            + "Return plain compact text, never a table, XML tag, or invented record. "
            + "Your first output token must not begin the word next."
        )
        summary_prefix_ids = list(current.tokens[: -len(observation_tokens)])
        summary_prompt_ids = summary_prefix_ids + _encode_text(
            tokenizer,
            format_summary_turn(result.observation, summary_instruction),
        )
        summary_available = context_budget - len(summary_prompt_ids)
        if summary_available <= 0:
            current.status = type(sample).Status.TRUNCATED
            break

        summary_segment = _new_segment(
            sample,
            prompt_ids=summary_prompt_ids,
            tokenizer=tokenizer,
            rollout_id=rollout_id,
            segment_order=segment_order,
            segment_kind="summary",
        )
        summary_sampling_params, summary_seed_record = sampling_params_for_generation(
            sampling_params,
            rollout_id=rollout_id,
            task_id=task_id,
            generation_kind="summary",
            generation_index=compactions_used,
        )
        summary_text, summary_tokens, summary_log_probs, summary_meta = await _sample_tokens(
            post=post,
            url=url,
            input_ids=summary_prompt_ids,
            sampling_params=summary_sampling_params,
            max_new_tokens=min(summary_cap, summary_available),
        )
        if summary_seed_record is not None:
            summary_segment.metadata.setdefault("compactionrl_sampling_seeds", []).append(
                summary_seed_record
            )
        summary_text, summary_tokens, summary_log_probs = strip_trailing_chat_end(
            tokenizer,
            summary_text,
            summary_tokens,
            summary_log_probs,
        )
        if not summary_tokens:
            summary_segment.status = type(sample).Status.ABORTED
            segments.append(summary_segment)
            break
        if summary_meta.get("finish_reason", {}).get("type") == "abort" or not summary_tokens:
            summary_segment.status = type(sample).Status.ABORTED
            segments.append(summary_segment)
            break
        _append_generated(
            summary_segment,
            args,
            summary_text,
            summary_tokens,
            summary_log_probs,
            summary_meta,
        )
        summary_segment.status = type(sample).Status.COMPLETED
        if summary_reward_mode in fidelity_reward_modes:
            metadata = dict(sample.metadata or {})
            if metadata.get("task_type") != "ordered_plan":
                raise ValueError(
                    f"{summary_reward_mode} reward requires an ordered_plan task"
                )
            answer = dict(metadata.get("answer") or {})
            if "plan" not in answer:
                raise ValueError(f"{summary_reward_mode} reward requires answer.plan")
            observed_milestones = observed_ordered_plan_milestones(
                str(answer["plan"]),
                metadata.get("relevant_event_indices") or (),
                int(environment.cursor),
            )
            fidelity = plan_summary_fidelity(summary_text, observed_milestones)
            fidelity_record = {
                "compaction_index": compactions_used,
                "records_observed": int(environment.cursor),
                **fidelity.as_dict(),
            }
            summary_fidelity_records.append(fidelity_record)
            summary_segment.metadata["compactionrl_summary_fidelity"] = fidelity_record
            summary_segment.train_metadata["compactionrl_summary_fidelity_f1"] = (
                fidelity.f1
            )
            if summary_token_credit_coefficient > 0.0:
                token_credit, token_credit_records = build_plan_token_credit_vector(
                    tokenizer,
                    summary_text,
                    summary_tokens,
                    observed_milestones,
                    post_coverage_tail_token_credit=(
                        post_coverage_tail_token_credit
                    ),
                    maximum_post_coverage_tail_mass=(
                        maximum_post_coverage_tail_mass
                    ),
                    negative_event_prefix_fraction=(
                        negative_event_prefix_fraction
                    ),
                    maximum_negative_event_prefix_tokens=(
                        maximum_negative_event_prefix_tokens
                    ),
                    negative_event_prefix_markers=(
                        negative_event_prefix_markers
                    ),
                )
                summary_segment.train_metadata[
                    "compactionrl_summary_token_credit"
                ] = token_credit
                summary_segment.metadata[
                    "compactionrl_summary_token_credit_records"
                ] = token_credit_records
        if not train_summaries:
            # Keep the sampled sibling so it remains part of critic training
            # and cross-trajectory distance. Only its actor gradient is masked.
            summary_segment.loss_mask = [0] * summary_segment.response_length
        summary_segment.metadata["compactionrl_policy_loss_enabled"] = train_summaries
        summary_segment.train_metadata["compactionrl_policy_loss_enabled"] = train_summaries
        segments.append(summary_segment)

        resume_text = "\n" + str(args.compactionrl_resume_template).format(summary=summary_text) + "\n"
        reconstructed_ids, kept_steps = reconstruct_prompt_ids(
            original_prompt_ids=original_prompt_ids,
            resume_ids=_encode_text(tokenizer, resume_text),
            atomic_steps=atomic_steps,
            keep_recent_steps=keep_recent,
            context_budget=context_budget,
        )
        summary_segment.metadata["compactionrl_kept_recent_steps"] = kept_steps
        summary_segment.metadata["compactionrl_dropped_steps"] = len(atomic_steps) - kept_steps
        compactions_used += 1
        segment_order += 1
        current = _new_segment(
            sample,
            prompt_ids=reconstructed_ids,
            tokenizer=tokenizer,
            rollout_id=rollout_id,
            segment_order=segment_order,
            segment_kind="execution",
        )
        current.metadata["compactionrl_prior_summary_sampled"] = True
        current.metadata["compactionrl_prior_summary_text"] = summary_text

    if current.response_length > 0 and current not in segments:
        if current.status == type(sample).Status.PENDING:
            current.status = type(sample).Status.COMPLETED
        segments.append(current)

    task_reward = final_reward
    summary_fidelity_multiplier = (
        aggregate_summary_fidelity(
            (record["f1"] for record in summary_fidelity_records),
            aggregation=summary_reward_aggregation,
        )
        if summary_reward_mode in fidelity_reward_modes
        else 1.0
    )
    if summary_reward_mode == "ordered_plan_dense_failure_fidelity":
        final_reward = shape_dense_failure_fidelity_reward(
            task_reward,
            summary_fidelity_multiplier,
        )
    else:
        final_reward = shape_terminal_reward(task_reward, summary_fidelity_multiplier)

    for segment in segments:
        segment.reward = final_reward
        segment.metadata["compactionrl_compactions_used"] = compactions_used
        segment.metadata["compactionrl_terminal_reward"] = final_reward
        segment.metadata["compactionrl_task_reward"] = task_reward
        segment.metadata["compactionrl_summary_reward_mode"] = summary_reward_mode
        segment.metadata["compactionrl_summary_reward_aggregation"] = (
            summary_reward_aggregation
        )
        segment.metadata["compactionrl_summary_fidelity_multiplier"] = (
            summary_fidelity_multiplier
        )
        segment.metadata["compactionrl_summary_fidelity_records"] = (
            summary_fidelity_records
        )
        segment.metadata["compactionrl_train_summaries"] = train_summaries
        segment.metadata["compactionrl_action_count"] = action_count
        segment.metadata["compactionrl_invalid_command_count"] = invalid_command_count
        segment.metadata["compactionrl_termination_reason"] = termination_reason
        segment.metadata["compactionrl_early_submit"] = termination_reason == "early_submit"
        segment.metadata["compactionrl_end_observed"] = bool(environment.end_observed)
        segment.metadata["compactionrl_records_observed"] = int(environment.cursor)
        segment.metadata["compactionrl_deterministic_sampling"] = deterministic_sampling
        segment.metadata["compactionrl_sampling_seed_base"] = sampling_seed_base

    completed = [
        segment
        for segment in segments
        if segment.status not in {type(sample).Status.ABORTED, type(sample).Status.TRUNCATED}
    ]
    if completed:
        validate_compact_samples(completed)
    return segments
