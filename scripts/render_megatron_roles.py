#!/usr/bin/env python3
"""Render role-specific slime Megatron settings without checkpoint collisions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def role_config(
    actor_save: str,
    critic_save: str,
    actor_load: str | None = None,
    critic_load: str | None = None,
) -> dict:
    if Path(actor_save) == Path(critic_save):
        raise ValueError("actor and critic save directories must differ")
    if (actor_load is None) != (critic_load is None):
        raise ValueError("actor and critic load directories must be provided together")
    payload = {
        "megatron": [
            {
                "name": "default",
                "role": "actor",
                "overrides": {
                    "lr": 2.0e-6,
                    "save": actor_save,
                    "compactionrl_training_role": "actor",
                },
            },
            {
                "name": "default",
                "role": "critic",
                "overrides": {
                    "lr": 3.0e-6,
                    "save": critic_save,
                    "compactionrl_training_role": "critic",
                    "compactionrl_custom_critic_advantages": True,
                },
            },
        ]
    }
    if actor_load is not None and critic_load is not None:
        payload["megatron"][0]["overrides"]["load"] = actor_load
        payload["megatron"][1]["overrides"]["load"] = critic_load
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--actor-save", required=True)
    parser.add_argument("--critic-save", required=True)
    parser.add_argument("--actor-load")
    parser.add_argument("--critic-load")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    payload = role_config(args.actor_save, args.critic_save, args.actor_load, args.critic_load)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
