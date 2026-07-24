#!/usr/bin/env python3
"""Exercise Phase-14 span alignment with the frozen training tokenizer."""

from __future__ import annotations

import argparse
import json

from transformers import AutoTokenizer

from integrations.slime.rollout import build_plan_token_credit_vector


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        local_files_only=True,
    )
    cases = [
        (
            "MILESTONES: prepare-35131, migrate-36501",
            ("prepare-35131", "migrate-36501"),
        ),
        (
            "prepare-35131 migrate-36501 prepare-35131 verify-99999",
            ("prepare-35131", "migrate-36501"),
        ),
        (
            "ORDERED PLAN: prepare-11111 > migrate-22222 > verify-33333",
            ("prepare-11111", "migrate-22222", "verify-33333"),
        ),
        (
            "prepare-44444 migrate-55555 and then redundant connective prose",
            ("prepare-44444", "migrate-55555"),
        ),
    ]
    records = []
    for text, observed in cases:
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        credit, occurrences = build_plan_token_credit_vector(
            tokenizer,
            text,
            token_ids,
            observed,
            post_coverage_tail_token_credit=-0.02,
            maximum_post_coverage_tail_mass=0.5,
        )
        tail_records = [
            record
            for record in occurrences
            if record["kind"] == "post_coverage_tail"
        ]
        tail_mass = sum(
            float(record["total_raw_credit"]) for record in tail_records
        )
        if tail_mass < -0.5 - 1e-9:
            raise ValueError("post-coverage tail credit exceeded its raw-mass cap")
        records.append(
            {
                "text": text,
                "sampled_token_count": len(token_ids),
                "nonzero_credit_tokens": sum(value != 0.0 for value in credit),
                "total_raw_credit": sum(credit),
                "tail_credit_tokens": sum(
                    len(record["token_positions"]) for record in tail_records
                ),
                "tail_raw_credit_mass": tail_mass,
                "occurrences": occurrences,
            }
        )
    print(
        json.dumps(
            {
                "passed": True,
                "tokenizer": tokenizer.name_or_path,
                "cases": records,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
