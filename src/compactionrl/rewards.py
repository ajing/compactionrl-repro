"""Auditable scalar reward shaping for compact long-horizon rollouts.

The report-faithful default remains the environment's terminal task reward.
The helpers here support opt-in experiments that make summary fidelity part of
that same scalar return instead of changing GAE, critic masks, or critic
architecture.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import re
from typing import Iterable, Sequence


PLAN_TOKEN_PATTERN = re.compile(r"\b(?:prepare|migrate|verify)-\d+\b")


@dataclass(frozen=True)
class SummaryFidelity:
    """Plan-token precision/recall evidence for one sampled summary."""

    expected_tokens: tuple[str, ...]
    extracted_tokens: tuple[str, ...]
    preserved_tokens: tuple[str, ...]
    invented_tokens: tuple[str, ...]
    repeated_tokens: tuple[str, ...]
    precision: float
    recall: float
    f1: float

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class PlanTokenOccurrence:
    """One auditable plan-token occurrence and its local credit class."""

    token: str
    start: int
    end: int
    kind: str

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def classify_plan_token_occurrences(
    summary: str,
    observed_milestones: Sequence[str],
) -> tuple[PlanTokenOccurrence, ...]:
    """Classify exact plan-token spans for token-local actor credit.

    The first occurrence of an observed milestone is supported. Later
    occurrences of that same milestone are repeated. Any token outside the
    observed milestone set is unsupported, including a future milestone.
    """

    expected = tuple(str(token) for token in observed_milestones)
    if len(set(expected)) != len(expected):
        raise ValueError("observed milestones must be unique")
    if any(not token for token in expected):
        raise ValueError("observed milestones cannot be empty strings")

    expected_set = set(expected)
    seen_supported: set[str] = set()
    occurrences = []
    for match in PLAN_TOKEN_PATTERN.finditer(str(summary)):
        token = match.group(0)
        if token not in expected_set:
            kind = "unsupported"
        elif token in seen_supported:
            kind = "repeated"
        else:
            kind = "supported"
            seen_supported.add(token)
        occurrences.append(
            PlanTokenOccurrence(
                token=token,
                start=match.start(),
                end=match.end(),
                kind=kind,
            )
        )
    return tuple(occurrences)


def observed_ordered_plan_milestones(
    plan: str,
    relevant_event_indices: Sequence[int],
    records_observed: int,
) -> tuple[str, ...]:
    """Return only milestones whose source records have already been read."""
    milestones = tuple(str(plan).split(">"))
    indices = tuple(int(index) for index in relevant_event_indices)
    if not milestones or any(not milestone for milestone in milestones):
        raise ValueError("ordered plan must contain non-empty >-separated milestones")
    if len(milestones) != len(indices):
        raise ValueError("ordered-plan milestones and relevant event indices are misaligned")
    if records_observed < 0:
        raise ValueError("records_observed cannot be negative")
    return tuple(
        milestone
        for milestone, event_index in zip(milestones, indices)
        if event_index < records_observed
    )


def plan_summary_fidelity(
    summary: str,
    observed_milestones: Sequence[str],
) -> SummaryFidelity:
    """Score an ordered-plan summary without rewarding duplication.

    Recall counts unique observed milestones preserved in the summary.
    Precision divides that same unique count by every extracted plan-token
    occurrence. Consequently both invented tokens and repeated correct tokens
    lower the bounded F1 score.
    """
    expected = tuple(str(token) for token in observed_milestones)
    if len(set(expected)) != len(expected):
        raise ValueError("observed milestones must be unique")
    if any(not token for token in expected):
        raise ValueError("observed milestones cannot be empty strings")

    extracted = tuple(PLAN_TOKEN_PATTERN.findall(str(summary)))
    expected_set = set(expected)
    extracted_set = set(extracted)
    preserved = tuple(token for token in expected if token in extracted_set)
    invented = tuple(token for token in extracted if token not in expected_set)
    seen: set[str] = set()
    repeated: list[str] = []
    for token in extracted:
        if token in seen:
            repeated.append(token)
        seen.add(token)

    if expected:
        recall = len(preserved) / len(expected)
    else:
        recall = 1.0
    if extracted:
        precision = len(preserved) / len(extracted)
    else:
        precision = 1.0 if not expected else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )
    return SummaryFidelity(
        expected_tokens=expected,
        extracted_tokens=extracted,
        preserved_tokens=preserved,
        invented_tokens=invented,
        repeated_tokens=tuple(repeated),
        precision=precision,
        recall=recall,
        f1=f1,
    )


def aggregate_summary_fidelity(
    scores: Iterable[float],
    *,
    aggregation: str = "minimum",
) -> float:
    """Aggregate per-summary scores while treating no-compaction as neutral."""
    values = tuple(float(score) for score in scores)
    if any(not math.isfinite(score) or not 0.0 <= score <= 1.0 for score in values):
        raise ValueError("summary fidelity scores must be finite and in [0, 1]")
    if not values:
        return 1.0
    if aggregation == "minimum":
        return min(values)
    if aggregation == "mean":
        return sum(values) / len(values)
    raise ValueError("summary fidelity aggregation must be minimum or mean")


def shape_terminal_reward(task_reward: float, summary_fidelity: float) -> float:
    """Make summary fidelity part of the shared scalar terminal return."""
    reward = float(task_reward)
    fidelity = float(summary_fidelity)
    if not math.isfinite(reward):
        raise ValueError("task reward must be finite")
    if not math.isfinite(fidelity) or not 0.0 <= fidelity <= 1.0:
        raise ValueError("summary fidelity must be finite and in [0, 1]")
    return reward * fidelity


def shape_dense_failure_fidelity_reward(
    task_reward: float,
    summary_fidelity: float,
) -> float:
    """Keep the success reward while ordering failed rollouts by fidelity.

    This opt-in engineering objective is defined for the binary ordered-plan
    verifier used by the simulation:

    ``R = task_reward + summary_fidelity - 1``.

    A successful rollout therefore receives exactly the same ``fidelity``
    return as the multiplicative phase-7 objective.  A failed rollout receives
    a value in ``[-1, 0]`` instead of collapsing every summary quality to zero.
    """
    reward = float(task_reward)
    fidelity = float(summary_fidelity)
    if not math.isfinite(reward) or reward not in {0.0, 1.0}:
        raise ValueError("dense failure-fidelity reward requires a binary task reward")
    if not math.isfinite(fidelity) or not 0.0 <= fidelity <= 1.0:
        raise ValueError("summary fidelity must be finite and in [0, 1]")
    return reward + fidelity - 1.0
