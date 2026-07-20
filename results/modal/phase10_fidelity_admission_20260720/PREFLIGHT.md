# Phase 10 preflight evidence

## Failed patch-parser attempt

The first any-success one-update attempt
`20260720T035325Z_24203debbadf_full_planphase10any_s199` did not begin
training. It exited after 5.42 seconds with return code 2 before Ray startup,
rollout generation, or an optimizer step because the local pinned-slime patch
had stale unified-diff hunk counts. The only training-log error is:

```text
error: corrupt patch at line 43
CompactionRL critic patch does not apply cleanly to pinned slime
```

The patch body already described the preregistered threshold intervention;
only its hunk metadata was invalid. The counts were corrected, the patch was
verified by forward apply plus reverse check against slime commit
`fb42ae456fac8166afb604f13b30d22bb3c75053`, and a local `git apply
--numstat` regression test was added. No phase-10 rollout, training artifact,
dev result, or test result existed when the repair was made.
