# Phase 17 causal-prefix credit postmortem

Phase 16 passed every mechanism and checkpoint gate but did not justify
scale-up. Its actor scored 52/60, compared with 54/60 for Phase 11 and 55/60
for Phase 15. The bounded tail reduced invention, but summary repetition rose
and mean summary length was effectively unchanged from Phase 15.

The stopping signal was much smaller than its nominal cap suggests. The live
batch contributed only `-0.2425` scaled tail mass. That is `1.65%` of the
`14.72` total auxiliary L1 and only `0.083%` of the `293.474` Phase-15
task-advantage L1 reference. In paired summary traces, 51/93 response lengths
were identical, 23 shortened, and 19 lengthened; the mean change was only
`-0.075` response tokens. Ten summaries newly acquired repetition while eight
lost it.

The more important defect is causal support. Phase 16 assigns `-1` raw credit
to the BPE span of a repeated or unsupported milestone. That directly lowers
the probability of the sampled correct milestone token, but the policy
decision that initiated a second `MILESTONES:` or `ORDERED PLAN:` field
occurred several tokens earlier. The observed regressions include malformed
alternatives such as `migrate-18`, `prepare-32487`, and `verify-35`. This is
consistent with token corruption rather than learning to omit a duplicate
structure.

Phase 17 therefore prototypes a mass-conserving causal prefix. For each
negative occurrence, 75% of its existing `-1` mass is redistributed over at
most eight otherwise-uncredited tokens immediately before the occurrence,
without crossing the preceding plan occurrence. The remaining 25% stays on
the occurrence. Supported credit, tail credit, total event mass, task returns,
task GAE, and the critic are unchanged. With the feature disabled, Phase-16
behavior is exactly preserved.

This value-function treatment is deliberate. The critic continues to estimate
task return across compacted trajectories; it is not asked to predict a
hand-authored summary-quality heuristic. The actor-only causal prefix provides
a bounded auxiliary eligibility support after task GAE. It is a local
credit-assignment correction, not a second value function.

All 263 local tests pass. A real
`/models/Qwen2.5-0.5B-Instruct` tokenizer preflight also passes in Modal CPU
app `ap-M5St5Mm9EbxIOkV4Xdk4tE`. In the structured duplicate case, five
available prefix BPE tokens receive exactly `-0.75` total mass and seven
occurrence BPE tokens receive `-0.25`; the event remains `-1`.

No GPU work is authorized. The next gate is a saved-rollout counterfactual
audit using exact sampled token IDs. It must show where the prefix mass lands,
prove that it does not overlap earlier occurrences, and quantify how often it
touches structural field-start tokens before any new training proposal.
