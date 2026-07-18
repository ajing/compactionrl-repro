"""Advantage estimators from the public CompactionRL paper.

The paper partitions one logical rollout into independently trainable execution
and summary segments.  It computes local GAE inside every segment and shifts an
earlier segment back to its logical trajectory position by multiplying it by
``(gamma * lambda) ** later_optimized_tokens``.

This module intentionally has no tensor-framework dependency.  The slime
adapter implements the same operations with torch tensors.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable, Sequence


@dataclass(frozen=True)
class SegmentSignals:
    """Token-level critic inputs for one independently optimized segment.

    ``rewards`` and ``values`` contain only optimized assistant-token
    positions.  Prompt, copied summary, tool-observation, and preserved-tail
    tokens must be removed before constructing this object.
    """

    rewards: tuple[float, ...]
    values: tuple[float, ...]
    kind: str = "execution"

    def __post_init__(self) -> None:
        if not self.rewards:
            raise ValueError("a trainable segment must contain at least one optimized token")
        if len(self.rewards) != len(self.values):
            raise ValueError("rewards and values must have the same token length")
        if self.kind not in {"execution", "summary"}:
            raise ValueError("kind must be 'execution' or 'summary'")
        if not all(isfinite(value) for value in (*self.rewards, *self.values)):
            raise ValueError("rewards and values must be finite")

    @property
    def token_count(self) -> int:
        return len(self.rewards)


@dataclass(frozen=True)
class SegmentEstimate:
    """Local and paper-corrected estimates for one segment."""

    kind: str
    local_advantages: tuple[float, ...]
    advantages: tuple[float, ...]
    returns: tuple[float, ...]
    later_optimized_tokens: int
    gae_lambda: float
    correction: float


def _tokenwise_corrections(
    segments: Sequence[SegmentSignals],
    gamma: float,
    lambdas: Sequence[float],
) -> tuple[float, ...]:
    """Return exact zero-critic boundary factors for segment-wise lambdas.

    A segment uses its own lambda for every transition originating in that
    segment.  This matters when short summaries and long execution responses
    receive different length-adaptive lambdas.  The paper does not disclose
    this mixed-lambda boundary convention, so it is exposed as an ablation
    instead of replacing the reported source-lambda approximation.
    """

    corrections = [1.0] * len(segments)
    for index in range(len(segments) - 2, -1, -1):
        next_segment = segments[index + 1]
        corrections[index] = (
            gamma
            * lambdas[index]
            * (gamma * lambdas[index + 1]) ** (next_segment.token_count - 1)
            * corrections[index + 1]
        )
    return tuple(corrections)


def _validate_discount(name: str, value: float) -> None:
    if not isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be finite and in [0, 1]")


def length_adaptive_lambda(response_length: int, alpha: float = 1.5) -> float:
    """Return the VAPO-style lambda disclosed by the paper.

    The report states ``lambda = 1 - 1 / (alpha * l)`` with ``alpha=1.5`` and
    ``l`` the response length.  It does not say whether ``l`` is measured per
    segment or per complete logical rollout.  This implementation uses the
    segment's optimized-token length; callers can pass explicit lambdas to
    :func:`cross_trajectory_gae` to test another interpretation.
    """

    if response_length <= 0:
        raise ValueError("response_length must be positive")
    if not isfinite(alpha) or alpha <= 0.0:
        raise ValueError("alpha must be positive and finite")
    value = 1.0 - 1.0 / (alpha * response_length)
    if not 0.0 <= value <= 1.0:
        raise ValueError("alpha * response_length must be at least 1")
    return value


def terminal_reward_vector(token_count: int, reward: float) -> tuple[float, ...]:
    """Place a segment's shared task reward on its final optimized token."""

    if token_count <= 0:
        raise ValueError("token_count must be positive")
    if not isfinite(reward):
        raise ValueError("reward must be finite")
    return (0.0,) * (token_count - 1) + (float(reward),)


def local_gae(
    rewards: Sequence[float],
    values: Sequence[float],
    *,
    gamma: float = 1.0,
    gae_lambda: float = 1.0,
    bootstrap_value: float = 0.0,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Compute standard backward-recursive token-level GAE for one segment."""

    _validate_discount("gamma", gamma)
    _validate_discount("gae_lambda", gae_lambda)
    if len(rewards) != len(values) or not rewards:
        raise ValueError("rewards and values must have the same non-zero length")
    if not isfinite(bootstrap_value):
        raise ValueError("bootstrap_value must be finite")

    advantages = [0.0] * len(rewards)
    next_advantage = 0.0
    next_value = float(bootstrap_value)
    for index in range(len(rewards) - 1, -1, -1):
        reward = float(rewards[index])
        value = float(values[index])
        if not isfinite(reward) or not isfinite(value):
            raise ValueError("rewards and values must be finite")
        delta = reward + gamma * next_value - value
        next_advantage = delta + gamma * gae_lambda * next_advantage
        advantages[index] = next_advantage
        next_value = value

    returns = tuple(advantage + float(value) for advantage, value in zip(advantages, values))
    return tuple(advantages), returns


def _resolve_lambdas(
    segments: Sequence[SegmentSignals],
    lambdas: float | Sequence[float] | None,
    alpha: float,
) -> tuple[float, ...]:
    if lambdas is None:
        resolved = tuple(length_adaptive_lambda(segment.token_count, alpha) for segment in segments)
    elif isinstance(lambdas, (int, float)):
        resolved = (float(lambdas),) * len(segments)
    else:
        resolved = tuple(float(value) for value in lambdas)
        if len(resolved) != len(segments):
            raise ValueError("one lambda is required for every segment")
    for value in resolved:
        _validate_discount("gae_lambda", value)
    return resolved


def cross_trajectory_gae(
    segments: Sequence[SegmentSignals],
    *,
    gamma: float = 1.0,
    lambdas: float | Sequence[float] | None = None,
    alpha: float = 1.5,
    correction_mode: str = "source_lambda",
) -> tuple[SegmentEstimate, ...]:
    """Apply CompactionRL's cross-trajectory correction.

    The segments must be in chronological order.  Local GAE treats every
    segment as independently terminal, matching the paper.  The complete local
    advantage is then shifted to its logical position. ``source_lambda`` uses
    the reported ``(gamma * lambda_s) ** N_after`` approximation.
    ``tokenwise_lambda`` uses the lambda belonging to the segment from which
    each transition originates; it is an explicit ambiguity ablation.

    Neither mode stitches learned values across reconstructed contexts. Use
    :func:`stitched_trajectory_gae` for that experimental target.
    """

    _validate_discount("gamma", gamma)
    if not segments:
        raise ValueError("at least one segment is required")
    if correction_mode not in {"source_lambda", "tokenwise_lambda"}:
        raise ValueError("correction_mode must be 'source_lambda' or 'tokenwise_lambda'")
    resolved_lambdas = _resolve_lambdas(segments, lambdas, alpha)

    suffix_counts = [0] * len(segments)
    running = 0
    for index in range(len(segments) - 1, -1, -1):
        suffix_counts[index] = running
        running += segments[index].token_count

    tokenwise_corrections = _tokenwise_corrections(
        segments, gamma, resolved_lambdas
    )
    estimates: list[SegmentEstimate] = []
    for segment_index, (segment, gae_lambda, later_tokens) in enumerate(
        zip(segments, resolved_lambdas, suffix_counts)
    ):
        local_advantages, _ = local_gae(
            segment.rewards,
            segment.values,
            gamma=gamma,
            gae_lambda=gae_lambda,
            bootstrap_value=0.0,
        )
        correction = (
            (gamma * gae_lambda) ** later_tokens
            if correction_mode == "source_lambda"
            else tokenwise_corrections[segment_index]
        )
        advantages = tuple(correction * value for value in local_advantages)
        returns = tuple(
            advantage + value for advantage, value in zip(advantages, segment.values)
        )
        estimates.append(
            SegmentEstimate(
                kind=segment.kind,
                local_advantages=local_advantages,
                advantages=advantages,
                returns=returns,
                later_optimized_tokens=later_tokens,
                gae_lambda=gae_lambda,
                correction=correction,
            )
        )
    return tuple(estimates)


def stitched_trajectory_gae(
    segments: Sequence[SegmentSignals],
    *,
    gamma: float = 1.0,
    lambdas: float | Sequence[float] | None = None,
    alpha: float = 1.5,
) -> tuple[SegmentEstimate, ...]:
    """Compute GAE over the chronological token stream across compactions.

    The caller supplies the logical reward stream: task reward should appear
    only once, on the final token of the final segment.  At a segment boundary
    the last value bootstraps from the first value of the next reconstructed
    segment instead of from zero.  This treats both contexts as adjacent states
    in one logical MDP and is therefore an experimental, compaction-aware value
    target rather than a claim about the paper's published estimator.
    """

    _validate_discount("gamma", gamma)
    if not segments:
        raise ValueError("at least one segment is required")
    resolved_lambdas = _resolve_lambdas(segments, lambdas, alpha)

    flat_rewards = [reward for segment in segments for reward in segment.rewards]
    flat_values = [value for segment in segments for value in segment.values]
    flat_lambdas = [
        gae_lambda
        for segment, gae_lambda in zip(segments, resolved_lambdas)
        for _ in range(segment.token_count)
    ]
    advantages = [0.0] * len(flat_values)
    next_advantage = 0.0
    next_value = 0.0
    for index in range(len(flat_values) - 1, -1, -1):
        delta = flat_rewards[index] + gamma * next_value - flat_values[index]
        next_advantage = delta + gamma * flat_lambdas[index] * next_advantage
        advantages[index] = next_advantage
        next_value = flat_values[index]

    estimates: list[SegmentEstimate] = []
    offset = 0
    remaining = sum(segment.token_count for segment in segments)
    for segment, gae_lambda in zip(segments, resolved_lambdas):
        count = segment.token_count
        remaining -= count
        segment_advantages = tuple(advantages[offset : offset + count])
        segment_returns = tuple(
            advantage + value
            for advantage, value in zip(segment_advantages, segment.values)
        )
        estimates.append(
            SegmentEstimate(
                kind=segment.kind,
                local_advantages=segment_advantages,
                advantages=segment_advantages,
                returns=segment_returns,
                later_optimized_tokens=remaining,
                gae_lambda=gae_lambda,
                correction=1.0,
            )
        )
        offset += count
    return tuple(estimates)


def full_terminal_gae_reference(
    token_counts: Iterable[int],
    reward: float,
    *,
    gamma: float = 1.0,
    gae_lambda: float = 1.0,
) -> tuple[tuple[float, ...], ...]:
    """Exact zero-critic GAE with one reward at the logical rollout's end.

    This reference is useful for testing the paper's distance correction.  It
    intentionally fixes values to zero because values across reconstructed
    context boundaries are not equivalent states; with non-zero critics, the
    paper estimator is explicitly only an approximation.
    """

    counts = tuple(int(count) for count in token_counts)
    if not counts or any(count <= 0 for count in counts):
        raise ValueError("token_counts must contain positive lengths")
    rewards = terminal_reward_vector(sum(counts), reward)
    advantages, _ = local_gae(rewards, (0.0,) * len(rewards), gamma=gamma, gae_lambda=gae_lambda)
    result: list[tuple[float, ...]] = []
    offset = 0
    for count in counts:
        result.append(advantages[offset : offset + count])
        offset += count
    return tuple(result)
