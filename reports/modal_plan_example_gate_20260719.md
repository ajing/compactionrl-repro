# Ordered-plan fixed-example learnability gate

Date: 2026-07-19

## Outcome

The final prompt-only calibration does not make ordered-plan extraction
reliably learnable for the frozen Qwen2.5-0.5B policy. With the entire trace
visible and one fixed fake-value demonstration in the terminal instruction,
the model solves 1/20 dev tasks (5%). The other 19 reach `END`, return valid
commands, and fail only on the plan value.

This closes the prompt-calibration branch. A compacted base-versus-CompactRL
comparison at this point would confound summary quality with a terminal
extraction skill that fails even without compaction.

## Fixed-example contract

The terminal instruction demonstrates only the operation:

```text
milestone 1 prepare-12345, milestone 2 migrate-23456, milestone 3 verify-34567
=> {"plan":"prepare-12345>migrate-23456>verify-34567"}
```

Those fake constants never equal the current task's verifier-private answer.
The versioned profile changes only ordered-plan terminal instructions; other
task types and the report-faithful default remain unchanged.

## Structural audit

The full-context control passes every structural gate:

- 20 fixed dev ordered-plan tasks;
- deterministic inference with rollout seed 42;
- 4096-token context;
- zero compactions and zero summary segments;
- zero truncated tasks, early submissions, or invalid commands;
- clean source commit `9d233479dd4b...`.

The result is therefore a genuine extraction failure, not a context-window or
protocol artifact.

## Bounded SFT warm-start

The next gate is a small train-only grammar SFT using the 80 ordered-plan rows
from `data/synthetic/train.jsonl` and their complete interactive transcripts.
The initial terminal-only masking recipe has a narrow passing window: 0/20 at
update 10, 20/20 at update 20, and 0/20 at update 30. Update 20 is a valid
gated candidate, but its late collapse motivates a corrected recipe that
supervises both legal action turns and final correct JSON. The important
constraint remains: no compaction summary is a supervised target. The full
diagnosis and corrected settings are recorded in
`reports/modal_plan_grammar_sft_20260719.md`.

This creates the required experimental separation:

1. grammar SFT must pass the no-compaction dev gate;
2. freeze that checkpoint and measure its compacted dev baseline;
3. initialize both CompactRL actor and critic from the same warm-start and
   train on train-only ordered-plan tasks;
4. compare compacted results on the identical 20 dev task IDs.

If step 1 fails, the 0.5B model/task pair is unsuitable for the long-horizon
demonstration. If step 1 passes but both compacted arms fail, the remaining
failure is summary-state transfer, which is precisely the intended CompactRL
target.

## Evidence

Evaluation metrics, held-out rows, manifest/status, and structural audit are
under `results/modal/plan_example_gate_20260719/`. Large transient Ray logs and
the rollout tensor dump remain on the Modal volume.

- evaluation: <https://modal.com/apps/ajing/main/ap-zB5fn6zAG7WNClocszmPLR>
