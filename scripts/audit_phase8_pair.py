#!/usr/bin/env python3
"""Audit one preregistered phase-8 control/dense-fidelity pair."""

from __future__ import annotations

try:
    from scripts.audit_phase7_pair import main
except ModuleNotFoundError:  # Support `python scripts/audit_phase8_pair.py`.
    from audit_phase7_pair import main


if __name__ == "__main__":
    main()
