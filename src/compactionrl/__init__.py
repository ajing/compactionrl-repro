"""Framework-neutral building blocks for reproducing CompactionRL."""

from .advantages import (
    SegmentEstimate,
    SegmentSignals,
    cross_trajectory_gae,
    full_terminal_gae_reference,
    length_adaptive_lambda,
    local_gae,
    terminal_reward_vector,
)
from .compaction import (
    CompactionConfig,
    CompactionController,
    HistoryStep,
    Message,
    ReconstructedContext,
)
from .losses import PPOLossBreakdown, PPOSegment, sequence_mean_ppo_loss, token_level_ppo_loss

__all__ = [
    "CompactionConfig",
    "CompactionController",
    "HistoryStep",
    "Message",
    "PPOLossBreakdown",
    "PPOSegment",
    "ReconstructedContext",
    "SegmentEstimate",
    "SegmentSignals",
    "cross_trajectory_gae",
    "full_terminal_gae_reference",
    "length_adaptive_lambda",
    "local_gae",
    "sequence_mean_ppo_loss",
    "terminal_reward_vector",
    "token_level_ppo_loss",
]
