"""Policy-agnostic context-compaction controller.

The controller owns only the state transition described in the paper.  The
rollout runtime remains responsible for sampling summary tokens from the same
trainable policy and recording their token IDs and behavior log-probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence


DEFAULT_SUMMARY_INSTRUCTION = """Create a compact continuation summary. Preserve the original goal, completed actions, important observations, unresolved errors, current state, and plausible next steps. Do not claim work that was not completed."""


def default_resume_message(summary: str) -> str:
    return (
        "Continue the original task from this compacted state. Treat the summary as prior context, "
        "verify uncertain claims when possible, and use the preserved recent tool interactions below.\n\n"
        f"COMPACTED STATE:\n{summary}"
    )


@dataclass(frozen=True)
class Message:
    role: str
    content: str

    def __post_init__(self) -> None:
        if not self.role or not isinstance(self.content, str):
            raise ValueError("messages require a role and string content")


@dataclass(frozen=True)
class HistoryStep:
    """Atomic assistant action plus its environment observation."""

    action: Message
    observation: Message

    def __post_init__(self) -> None:
        if self.action.role != "assistant":
            raise ValueError("a history step action must have role='assistant'")
        if self.observation.role not in {"tool", "user", "environment"}:
            raise ValueError("an observation must be tool, user, or environment context")

    @property
    def messages(self) -> tuple[Message, Message]:
        return (self.action, self.observation)


@dataclass(frozen=True)
class CompactionConfig:
    context_budget: int
    trigger_threshold: int
    keep_recent_steps: int = 2
    max_compactions: int = 3

    def __post_init__(self) -> None:
        if self.context_budget <= 0:
            raise ValueError("context_budget must be positive")
        if not 0 < self.trigger_threshold <= self.context_budget:
            raise ValueError("trigger_threshold must be in (0, context_budget]")
        if self.keep_recent_steps < 0:
            raise ValueError("keep_recent_steps cannot be negative")
        if self.max_compactions < 0:
            raise ValueError("max_compactions cannot be negative")


@dataclass(frozen=True)
class ReconstructedContext:
    messages: tuple[Message, ...]
    kept_steps: int
    dropped_steps: int
    token_count: int


TokenCounter = Callable[[Sequence[Message]], int]
ResumeBuilder = Callable[[str], str]


class CompactionController:
    """Implement trigger, summary prompt, and summary-plus-tail reconstruction."""

    def __init__(
        self,
        config: CompactionConfig,
        token_counter: TokenCounter,
        *,
        summary_instruction: str = DEFAULT_SUMMARY_INSTRUCTION,
        resume_builder: ResumeBuilder = default_resume_message,
    ) -> None:
        self.config = config
        self.token_counter = token_counter
        self.summary_instruction = summary_instruction
        self.resume_builder = resume_builder

    @staticmethod
    def history(system_prompt: str, user_instruction: str, steps: Sequence[HistoryStep]) -> tuple[Message, ...]:
        messages: list[Message] = [Message("system", system_prompt), Message("user", user_instruction)]
        for step in steps:
            messages.extend(step.messages)
        return tuple(messages)

    def remaining_tokens(self, messages: Sequence[Message]) -> int:
        return self.config.context_budget - self.token_counter(messages)

    def should_compact(self, messages: Sequence[Message], *, compactions_used: int) -> bool:
        if compactions_used >= self.config.max_compactions:
            return False
        # The paper uses a strict inequality: C - |h_t| < T_comp.
        return self.remaining_tokens(messages) < self.config.trigger_threshold

    def summary_prompt(self, messages: Sequence[Message]) -> tuple[Message, ...]:
        return tuple(messages) + (Message("user", self.summary_instruction),)

    def reconstruct(
        self,
        *,
        system_prompt: str,
        summary: str,
        steps: Sequence[HistoryStep],
    ) -> ReconstructedContext:
        """Build ``system + resume(summary) + newest k atomic steps``.

        ``k`` begins at the configured value (two in the paper) and is reduced
        until the reconstructed chat fits.  A summary that cannot fit even
        without a history tail is rejected rather than silently truncated.
        """

        max_keep = min(self.config.keep_recent_steps, len(steps))
        for keep in range(max_keep, -1, -1):
            messages: list[Message] = [
                Message("system", system_prompt),
                Message("user", self.resume_builder(summary)),
            ]
            for step in steps[len(steps) - keep :] if keep else ():
                messages.extend(step.messages)
            token_count = self.token_counter(messages)
            if token_count <= self.config.context_budget:
                return ReconstructedContext(
                    messages=tuple(messages),
                    kept_steps=keep,
                    dropped_steps=len(steps) - keep,
                    token_count=token_count,
                )
        raise ValueError("the system prompt and generated summary do not fit the context budget")


def whitespace_token_count(messages: Sequence[Message]) -> int:
    """A toy counter for examples; real runs must use the model chat template."""

    return sum(len(message.content.split()) + 1 for message in messages)
