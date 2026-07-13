"""Small, auditable PPO loss reducers used by the reproduction tests."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite
from typing import Sequence


@dataclass(frozen=True)
class PPOSegment:
    old_log_probs: tuple[float, ...]
    new_log_probs: tuple[float, ...]
    advantages: tuple[float, ...]
    loss_mask: tuple[bool, ...] = ()

    def __post_init__(self) -> None:
        length = len(self.advantages)
        if length == 0 or len(self.old_log_probs) != length or len(self.new_log_probs) != length:
            raise ValueError("log-probabilities and advantages must have the same non-zero length")
        if self.loss_mask and len(self.loss_mask) != length:
            raise ValueError("loss_mask must be empty or match the token length")
        if not all(isfinite(value) for value in (*self.old_log_probs, *self.new_log_probs, *self.advantages)):
            raise ValueError("PPO inputs must be finite")

    @property
    def mask(self) -> tuple[bool, ...]:
        return self.loss_mask or (True,) * len(self.advantages)


@dataclass(frozen=True)
class PPOLossBreakdown:
    loss: float
    unclipped_loss: float
    clip_fraction: float
    token_count: int


def _token_terms(
    segment: PPOSegment,
    *,
    epsilon_low: float,
    epsilon_high: float,
) -> list[tuple[float, float, bool]]:
    terms: list[tuple[float, float, bool]] = []
    for old_log_prob, new_log_prob, advantage, keep in zip(
        segment.old_log_probs,
        segment.new_log_probs,
        segment.advantages,
        segment.mask,
    ):
        if not keep:
            continue
        ratio = exp(new_log_prob - old_log_prob)
        clipped_ratio = min(max(ratio, 1.0 - epsilon_low), 1.0 + epsilon_high)
        surrogate = min(ratio * advantage, clipped_ratio * advantage)
        terms.append((-surrogate, -(ratio * advantage), ratio != clipped_ratio))
    return terms


def _validate_epsilons(epsilon_low: float, epsilon_high: float) -> None:
    if not 0.0 <= epsilon_low < 1.0:
        raise ValueError("epsilon_low must be in [0, 1)")
    if epsilon_high < 0.0 or not isfinite(epsilon_high):
        raise ValueError("epsilon_high must be non-negative and finite")


def token_level_ppo_loss(
    segments: Sequence[PPOSegment],
    *,
    epsilon_low: float = 0.2,
    epsilon_high: float | None = None,
) -> PPOLossBreakdown:
    """Compute the paper's global optimized-token-normalized PPO loss."""

    epsilon_high = epsilon_low if epsilon_high is None else epsilon_high
    _validate_epsilons(epsilon_low, epsilon_high)
    terms = [
        term
        for segment in segments
        for term in _token_terms(segment, epsilon_low=epsilon_low, epsilon_high=epsilon_high)
    ]
    if not terms:
        raise ValueError("at least one loss-mask token must be enabled")
    count = len(terms)
    return PPOLossBreakdown(
        loss=sum(term[0] for term in terms) / count,
        unclipped_loss=sum(term[1] for term in terms) / count,
        clip_fraction=sum(float(term[2]) for term in terms) / count,
        token_count=count,
    )


def sequence_mean_ppo_loss(
    segments: Sequence[PPOSegment],
    *,
    epsilon_low: float = 0.2,
    epsilon_high: float | None = None,
) -> PPOLossBreakdown:
    """Ablation: average each segment first, then average the segments."""

    epsilon_high = epsilon_low if epsilon_high is None else epsilon_high
    _validate_epsilons(epsilon_low, epsilon_high)
    per_segment: list[tuple[float, float, float, int]] = []
    for segment in segments:
        terms = _token_terms(segment, epsilon_low=epsilon_low, epsilon_high=epsilon_high)
        if not terms:
            continue
        count = len(terms)
        per_segment.append(
            (
                sum(term[0] for term in terms) / count,
                sum(term[1] for term in terms) / count,
                sum(float(term[2]) for term in terms) / count,
                count,
            )
        )
    if not per_segment:
        raise ValueError("at least one segment must contain an enabled loss token")
    count = len(per_segment)
    return PPOLossBreakdown(
        loss=sum(item[0] for item in per_segment) / count,
        unclipped_loss=sum(item[1] for item in per_segment) / count,
        clip_fraction=sum(item[2] for item in per_segment) / count,
        token_count=sum(item[3] for item in per_segment),
    )
