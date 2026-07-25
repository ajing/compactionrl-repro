"""Fail-closed budget gates for the bounded Phase-17 mechanism probes."""

from __future__ import annotations

from typing import Any, Mapping


def validate_phase17_training_budget(
    protocol: Mapping[str, Any],
    **settings: Any,
) -> None:
    gate = protocol["cost_gate"]
    if not gate.get("modal_training_authorized", False):
        raise RuntimeError("Phase-17 Modal training is on hold")
    history = gate.get("training_attempt_history") or []
    maximum_attempts = int(gate.get("maximum_attempts", -1))
    if maximum_attempts != 2:
        raise ValueError("Phase-17 protocol permits exactly two total attempts")
    if len(history) >= maximum_attempts:
        raise RuntimeError("Phase-17 mechanism probe has no attempt remaining")
    expected = protocol.get("frozen_training_settings")
    if not isinstance(expected, Mapping):
        raise RuntimeError("Phase-17 has no registered GPU training protocol")
    mismatches = {
        key: {"actual": settings.get(key), "expected": value}
        for key, value in expected.items()
        if settings.get(key) != value
    }
    if mismatches:
        raise ValueError(f"Phase-17 frozen training settings differ: {mismatches}")
    max_seconds = int(settings["max_run_seconds"])
    if max_seconds * 4 / 60 > float(gate.get("maximum_gpu_minutes", -1)):
        raise ValueError("Phase-17 mechanism probe exceeds its 4xA10 GPU-minute cap")
    consumed_gpu_minutes = sum(
        float(row.get("function_elapsed_gpu_minutes_upper_bound", 0.0))
        for row in history
    )
    if (
        consumed_gpu_minutes + max_seconds * 4 / 60
        > float(gate.get("maximum_cumulative_gpu_minutes", -1))
    ):
        raise ValueError("Phase-17 mechanism probes exceed their cumulative GPU cap")


def validate_phase17_evaluation_budget(
    protocol: Mapping[str, Any],
    **_settings: Any,
) -> None:
    if not protocol["cost_gate"].get("modal_evaluation_authorized", False):
        raise RuntimeError("Phase-17 Modal evaluation is on hold")
    raise RuntimeError("Phase-17 has no registered evaluation protocol")
