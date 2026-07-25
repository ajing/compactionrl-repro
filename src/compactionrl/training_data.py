"""Deterministic training-data routing for Modal experiment profiles."""

from __future__ import annotations


def training_prompt_dataset(training_profile: str) -> str:
    """Return the frozen dataset namespace for a training profile."""

    profile = str(training_profile)
    for phase in range(10, 18):
        if profile.startswith(f"ordered_plan_phase{phase}"):
            return "synthetic_phase10"
    for phase in range(3, 10):
        if profile.startswith(f"ordered_plan_phase{phase}"):
            return f"synthetic_phase{phase}"
    if profile.startswith("ordered_plan_"):
        return "synthetic"
    return "synthetic"


def training_prompt_data_path(
    training_profile: str,
    *,
    root: str = "/workspace/compactionrl-repro/data",
) -> str:
    """Resolve the exact JSONL path consumed by slime training."""

    dataset = training_prompt_dataset(training_profile)
    filename = (
        "ordered_plan_train.jsonl"
        if str(training_profile).startswith("ordered_plan_")
        else "curriculum_train.jsonl"
    )
    return f"{root}/{dataset}/{filename}"
