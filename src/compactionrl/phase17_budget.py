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
    raise RuntimeError("Phase-17 authorization requires a separately registered attempt")


def validate_phase17_evaluation_budget(
    protocol: Mapping[str, Any],
    **_settings: Any,
) -> None:
    if not protocol["cost_gate"].get("modal_evaluation_authorized", False):
        raise RuntimeError("Phase-17 Modal evaluation is on hold")
    raise RuntimeError("Phase-17 has no registered evaluation protocol")
