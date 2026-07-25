"""Fail-closed budget gates for the offline-only Phase-17 profile."""

from __future__ import annotations

from typing import Any, Mapping


def validate_phase17_training_budget(
    protocol: Mapping[str, Any],
    **settings: Any,
) -> None:
    gate = protocol["cost_gate"]
    if not gate.get("modal_training_authorized", False):
        raise RuntimeError("Phase-17 Modal training is on hold")
    if gate.get("training_attempt_history"):
        raise RuntimeError("Phase-17 mechanism probe has no attempt remaining")
    if int(gate.get("maximum_attempts", -1)) != 1:
        raise ValueError("Phase-17 mechanism probe permits exactly one attempt")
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


def validate_phase17_evaluation_budget(
    protocol: Mapping[str, Any],
    **_settings: Any,
) -> None:
    if not protocol["cost_gate"].get("modal_evaluation_authorized", False):
        raise RuntimeError("Phase-17 Modal evaluation is on hold")
    raise RuntimeError("Phase-17 has no registered evaluation protocol")
