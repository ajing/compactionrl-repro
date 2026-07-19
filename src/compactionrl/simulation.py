"""Deterministic synthetic long-horizon tasks for compaction experiments.

The simulator exposes records one at a time through a tiny ``next``/``submit``
command grammar.  Task-relevant state occurs before several distractor records,
so a short recent-history tail is insufficient at submission time.  The model
must preserve facts in its generated compaction summary.

The data is intentionally simple enough that the verifier is deterministic.
It tests memory transfer across compaction, not general coding ability.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import random
from typing import Any, Iterable, Mapping


TASK_TYPES = ("early_fact", "latest_update", "ordered_plan")
DISTRACTOR_VOCAB = (
    "amber",
    "archive",
    "batch",
    "cobalt",
    "delta",
    "drift",
    "ember",
    "falcon",
    "gamma",
    "harbor",
    "index",
    "juniper",
    "ledger",
    "matrix",
    "nebula",
    "orbit",
    "quartz",
    "relay",
    "signal",
    "tundra",
    "vector",
    "willow",
    "xenon",
    "yarrow",
    "zenith",
)

PROMPT = """You are operating a sequential records console. Records may contain authoritative state updates and irrelevant distractors. Preserve only the latest task-relevant state. Follow the tagged instruction in the newest user turn. For <action_instruction>, output exactly one command line and no explanation. For <summary_instruction>, output only a compact memory summary; never reply with next. Begin now by outputting exactly: next"""


def canonical_json(value: Mapping[str, str]) -> str:
    return json.dumps(dict(value), sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class SimulationConfig:
    seed: int
    split_sizes: dict[str, int]
    event_count_min: int
    event_count_max: int
    distractor_words: int
    context_budget: int
    trigger_threshold: int
    keep_recent_steps: int
    max_compactions: int
    namespace: str = ""

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "SimulationConfig":
        dataset = data["dataset"]
        compaction = data["compaction"]
        config = cls(
            seed=int(dataset["seed"]),
            split_sizes={name: int(size) for name, size in dataset["split_sizes"].items()},
            event_count_min=int(dataset["event_count_min"]),
            event_count_max=int(dataset["event_count_max"]),
            distractor_words=int(dataset["distractor_words"]),
            context_budget=int(compaction["context_budget"]),
            trigger_threshold=int(compaction["trigger_threshold"]),
            keep_recent_steps=int(compaction["keep_recent_steps"]),
            max_compactions=int(compaction["max_compactions"]),
            namespace=str(dataset.get("namespace", "")),
        )
        config.validate()
        return config

    def validate(self) -> None:
        if set(self.split_sizes) != {"train", "dev", "test"}:
            raise ValueError("split_sizes must contain train, dev, and test")
        if any(size <= 0 for size in self.split_sizes.values()):
            raise ValueError("all split sizes must be positive")
        if self.event_count_min < 12 or self.event_count_max < self.event_count_min:
            raise ValueError("event count range must be ordered and start at 12 or more")
        if self.distractor_words < 8:
            raise ValueError("distractors must be long enough to create context pressure")
        if not 0 < self.trigger_threshold < self.context_budget:
            raise ValueError("trigger_threshold must be in (0, context_budget)")
        if self.keep_recent_steps < 0 or self.max_compactions <= 0:
            raise ValueError("invalid compaction tail or limit")
        if self.namespace and not all(
            character.isalnum() or character in {"-", "_"}
            for character in self.namespace
        ):
            raise ValueError("dataset namespace must use letters, digits, '-' or '_'")


@dataclass(frozen=True)
class StepResult:
    observation: str
    reward: float
    done: bool
    reason: str


class SyntheticMemoryEnv:
    """Deterministic verifier environment for one generated JSONL row."""

    def __init__(self, row: Mapping[str, Any]) -> None:
        self.row = row
        self.events = tuple(row["metadata"]["events"])
        self.answer = dict(row["metadata"]["answer"])
        self.cursor = 0
        self.end_observed = False
        self.done = False

    def reset(self) -> str:
        self.cursor = 0
        self.end_observed = False
        self.done = False
        return str(self.row["prompt"])

    def step(self, command: str) -> StepResult:
        if self.done:
            return StepResult("Episode already terminated.", 0.0, True, "already_done")
        command = command.strip()
        if command == "next":
            if self.cursor < len(self.events):
                event = self.events[self.cursor]
                self.cursor += 1
                return StepResult(str(event["text"]), 0.0, False, "record")
            self.end_observed = True
            return StepResult("END. Return the requested JSON object now.", 0.0, False, "end")
        is_prefixed_submission = command.startswith("submit ")
        is_json_submission = command.startswith("{")
        if is_prefixed_submission or is_json_submission:
            self.done = True
            if not self.end_observed:
                return StepResult("Rejected: END was not observed.", 0.0, True, "early_submit")
            payload = command[len("submit ") :] if is_prefixed_submission else command
            try:
                submitted = json.loads(payload)
            except json.JSONDecodeError:
                return StepResult("Rejected: invalid JSON.", 0.0, True, "invalid_json")
            correct = submitted == self.answer
            return StepResult(
                "Accepted." if correct else "Rejected: state mismatch.",
                float(correct),
                True,
                "correct" if correct else "wrong_answer",
            )
        return StepResult("Unknown command. Use `next`; after END return the JSON object.", 0.0, False, "invalid_command")


def oracle_commands(row: Mapping[str, Any]) -> tuple[str, ...]:
    return ("next",) * (len(row["metadata"]["events"]) + 1) + (str(row["label"]),)


def run_oracle(row: Mapping[str, Any]) -> StepResult:
    env = SyntheticMemoryEnv(row)
    env.reset()
    result = StepResult("", 0.0, False, "not_started")
    for command in oracle_commands(row):
        result = env.step(command)
    return result


def _random_token(rng: random.Random, prefix: str) -> str:
    return f"{prefix}-{rng.randrange(10_000, 99_999)}"


def _distractor(rng: random.Random, event_id: int, words: int) -> dict[str, Any]:
    body = " ".join(rng.choice(DISTRACTOR_VOCAB) for _ in range(words))
    decoy = rng.randrange(100_000, 999_999)
    return {
        "event_id": event_id,
        "kind": "distractor",
        "relevant": False,
        "text": (
            f"Audit record {event_id}: {body}. Incidental reference {decoy}; "
            "this record does not change the requested state."
        ),
    }


def _make_early_fact(rng: random.Random, events: list[dict[str, Any]]) -> tuple[dict[str, str], list[int], str]:
    key = rng.choice(("access_code", "vault_token", "release_pin"))
    value = str(rng.randrange(100_000, 999_999))
    position = 1
    events[position] = {
        "event_id": position,
        "kind": "fact",
        "relevant": True,
        "text": f"Authoritative fact: the required {key} is {value}. Preserve this exact value.",
    }
    answer = {key: value}
    return answer, [position], f"Current state: {key}={value}."


def _make_latest_update(rng: random.Random, events: list[dict[str, Any]]) -> tuple[dict[str, str], list[int], str]:
    key = rng.choice(("deployment_region", "active_channel", "routing_target"))
    count = len(events)
    positions = [1, count // 3, min(2 * count // 3, count - 5)]
    values = [_random_token(rng, prefix) for prefix in ("old", "mid", "final")]
    for update_number, (position, value) in enumerate(zip(positions, values), start=1):
        events[position] = {
            "event_id": position,
            "kind": "update",
            "relevant": True,
            "text": (
                f"Authoritative update {update_number}: set {key}={value}. "
                "This supersedes every earlier value for the same key."
            ),
        }
    answer = {key: values[-1]}
    return answer, positions, f"Latest state: {key}={values[-1]}; earlier values are stale."


def _make_ordered_plan(rng: random.Random, events: list[dict[str, Any]]) -> tuple[dict[str, str], list[int], str]:
    count = len(events)
    positions = [1, count // 3, min(2 * count // 3, count - 5)]
    milestones = [_random_token(rng, prefix) for prefix in ("prepare", "migrate", "verify")]
    for order, (position, milestone) in enumerate(zip(positions, milestones), start=1):
        events[position] = {
            "event_id": position,
            "kind": "milestone",
            "relevant": True,
            "text": f"Required plan milestone {order}: {milestone}. Preserve the milestone order.",
        }
    plan = ">".join(milestones)
    return {"plan": plan}, positions, f"Ordered plan: {plan}."


TASK_BUILDERS = {
    "early_fact": _make_early_fact,
    "latest_update": _make_latest_update,
    "ordered_plan": _make_ordered_plan,
}


def generate_row(config: SimulationConfig, split: str, index: int, task_type: str) -> dict[str, Any]:
    if split not in config.split_sizes:
        raise ValueError(f"unknown split: {split}")
    if task_type not in TASK_BUILDERS:
        raise ValueError(f"unknown task type: {task_type}")
    rng = random.Random(f"{config.seed}:{split}:{index}:{task_type}")
    event_count = rng.randint(config.event_count_min, config.event_count_max)
    events = [_distractor(rng, event_id, config.distractor_words) for event_id in range(event_count)]
    answer, relevant_positions, oracle_summary = TASK_BUILDERS[task_type](rng, events)
    namespace = f"-{config.namespace}" if config.namespace else ""
    task_id = f"sim{namespace}-{split}-{index:05d}-{task_type}"
    row = {
        "prompt": PROMPT,
        "label": canonical_json(answer),
        "metadata": {
            "task_id": task_id,
            "split": split,
            "task_type": task_type,
            "source_name": "compactionrl_synthetic_memory",
            "events": events,
            "answer": answer,
            "oracle_summary": oracle_summary,
            "relevant_event_indices": relevant_positions,
            "last_relevant_event": max(relevant_positions),
            "events_after_last_relevant": event_count - max(relevant_positions) - 1,
            "recommended_compaction": {
                "context_budget": config.context_budget,
                "trigger_threshold": config.trigger_threshold,
                "keep_recent_steps": config.keep_recent_steps,
                "max_compactions": config.max_compactions,
                "token_count_note": "Use the served model chat template; whitespace counts are only dataset diagnostics.",
            },
        },
    }
    return row


def generate_dataset(config: SimulationConfig) -> dict[str, list[dict[str, Any]]]:
    dataset: dict[str, list[dict[str, Any]]] = {}
    for split, size in config.split_sizes.items():
        rows = [generate_row(config, split, index, TASK_TYPES[index % len(TASK_TYPES)]) for index in range(size)]
        random.Random(f"{config.seed}:{split}:shuffle").shuffle(rows)
        dataset[split] = rows
    return dataset


def dataset_statistics(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    if not rows:
        raise ValueError("cannot summarize an empty dataset")
    type_counts = {task_type: 0 for task_type in TASK_TYPES}
    event_counts = []
    observation_words = []
    safe_tail_count = 0
    ids = set()
    for row in rows:
        metadata = row["metadata"]
        task_id = metadata["task_id"]
        if task_id in ids:
            raise ValueError(f"duplicate task_id: {task_id}")
        ids.add(task_id)
        type_counts[metadata["task_type"]] += 1
        events = metadata["events"]
        event_counts.append(len(events))
        observation_words.extend(len(event["text"].split()) for event in events)
        if metadata["events_after_last_relevant"] > metadata["recommended_compaction"]["keep_recent_steps"]:
            safe_tail_count += 1
    return {
        "rows": len(rows),
        "task_type_counts": type_counts,
        "average_events": sum(event_counts) / len(event_counts),
        "min_events": min(event_counts),
        "max_events": max(event_counts),
        "average_observation_words": sum(observation_words) / len(observation_words),
        "required_state_outside_recent_tail_fraction": safe_tail_count / len(rows),
    }


def load_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
