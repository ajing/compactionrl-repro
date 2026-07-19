#!/usr/bin/env python3
"""Audit that a held-out evaluation is a valid no-compaction control."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _check(checks: list[dict[str, Any]], name: str, passed: bool, detail: Any) -> None:
    checks.append({"name": name, "passed": bool(passed), "detail": detail})


def audit_full_context(
    evaluation: dict[str, Any],
    manifest: dict[str, Any],
    *,
    expected_tasks: int = 60,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    rows = list(evaluation.get("task_rows") or [])
    _check(
        checks,
        "full_context_profile_recorded",
        manifest.get("full_context") is True
        and str(manifest.get("evaluation_profile", "")).startswith("fullctx4096")
        and int(manifest.get("eval_max_context_len", 0)) == 4096,
        {
            "full_context": manifest.get("full_context"),
            "evaluation_profile": manifest.get("evaluation_profile"),
            "eval_max_context_len": manifest.get("eval_max_context_len"),
        },
    )
    _check(
        checks,
        "no_compaction_config_recorded",
        str(manifest.get("compaction_config_path", "")).endswith(
            (
                "/compactionrl_full_context.yaml",
                "/compactionrl_full_context_plan_schema.yaml",
                "/compactionrl_full_context_plan_example.yaml",
            )
        ),
        manifest.get("compaction_config_path"),
    )
    _check(
        checks,
        "expected_task_count",
        len(rows) == expected_tasks and int(evaluation.get("tasks", 0)) == expected_tasks,
        {"task_rows": len(rows), "reported_tasks": evaluation.get("tasks")},
    )
    compacted_tasks = int(evaluation.get("compacted_tasks", -1))
    row_compactions = [int(row.get("compactions", -1)) for row in rows]
    _check(
        checks,
        "zero_compactions",
        compacted_tasks == 0
        and evaluation.get("mean_compactions") == 0
        and all(value == 0 for value in row_compactions),
        {
            "compacted_tasks": compacted_tasks,
            "mean_compactions": evaluation.get("mean_compactions"),
            "max_row_compactions": max(row_compactions, default=None),
        },
    )
    summary_segments = [int(row.get("summary_segments", -1)) for row in rows]
    summary_tokens = [int(row.get("summary_tokens", -1)) for row in rows]
    _check(
        checks,
        "zero_summary_generation",
        evaluation.get("mean_summary_tokens") == 0
        and all(value == 0 for value in summary_segments)
        and all(value == 0 for value in summary_tokens),
        {
            "mean_summary_tokens": evaluation.get("mean_summary_tokens"),
            "max_summary_segments": max(summary_segments, default=None),
            "max_summary_tokens": max(summary_tokens, default=None),
        },
    )
    truncated = [row for row in rows if bool(row.get("truncated"))]
    _check(
        checks,
        "context_budget_did_not_truncate",
        evaluation.get("truncated_rate") == 0 and not truncated,
        {
            "truncated_rate": evaluation.get("truncated_rate"),
            "truncated_task_ids": [row.get("task_id") for row in truncated],
        },
    )
    failed = [check["name"] for check in checks if not check["passed"]]
    return {
        "schema_version": 1,
        "passed": not failed,
        "failed_checks": failed,
        "checks": checks,
        "behavior": {
            "exact_matches": evaluation.get("exact_matches"),
            "by_task_type": evaluation.get("by_task_type"),
            "invalid_command_rate": evaluation.get("invalid_command_rate"),
            "early_submit_rate": evaluation.get("early_submit_rate"),
            "termination_reasons": evaluation.get("termination_reasons"),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--expected-tasks", type=int, default=60)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    evaluation = json.loads(Path(args.evaluation).read_text(encoding="utf-8"))
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    report = audit_full_context(
        evaluation,
        manifest,
        expected_tasks=args.expected_tasks,
    )
    serialized = json.dumps(report, indent=2, sort_keys=True) + "\n"
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
