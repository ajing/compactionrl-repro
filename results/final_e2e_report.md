# CompactionRL reproduction: final E2E report

## Result

**PASS.** The controlled long-horizon experiment and the live pinned-slime
one-update integration both passed their independent gates.

| Evidence layer | Result |
| --- | --- |
| 96-step causal experiment | 99.69% joint vs 51.81% frozen |
| Minimum joint seed | 99.67% |
| Joint minus frozen | 47.88 percentage points |
| Live compact logical rollouts | 3 |
| Live trainable samples | 16 |
| Positive trainable segment rewards | 0 / 16 |
| Live train groups independently audited | 4 |
| Maximum advantage parity error | 6.98e-06 |
| Maximum return parity error | 6.98e-06 |
| Actor gradient norms | [43.06480740371133] |
| Critic gradient norms | [3825.2558084394827] |
| Post-update checkpoint files | 11 |

## Reproducibility identity

- Reproduction commit: `efd6e8a7e06bcf33bdde0554a166213d980af342`
- slime commit: `fb42ae456fac8166afb604f13b30d22bb3c75053`
- Model: `Qwen/Qwen2.5-0.5B-Instruct`
- Remote run: `20260717T191232Z_efd6e8a7e06b`
- Modal task: `ta-01KXRQX3HHXT0SNW4Z6XH4JHTR`
- GPU job elapsed time: `354.5` seconds
- GPUs: 0, NVIDIA A10, GPU-56fbdf69-bc91-58b0-883f-1da22faea115, 23028 MiB, 580.95.05<br>1, NVIDIA A10, GPU-7a0fddb6-9a6c-ef71-b822-818103444b47, 23028 MiB, 580.95.05<br>2, NVIDIA A10, GPU-f3c7d2d0-0ace-41f7-a188-290a18b30923, 23028 MiB, 580.95.05<br>3, NVIDIA A10, GPU-a7d6f8de-ce94-9dc8-fd47-aea123bdf696, 23028 MiB, 580.95.05

## Long-horizon path

The controlled environment spans 96 steps and
compacts at steps [24, 48, 72]. Seeds
[7, 17, 29] all passed the preregistered gate. The final two-step
recent tail cannot contain the hidden fact from step 1; the trained summary
channel must transmit it through every reset.

## Live E2E gate

The live Qwen/slime run had to show an execution-summary-execution path, exact
token provenance masks, shared logical-rollout rewards, independently
recomputed cross-trajectory GAE within `5e-5`, nonzero finite actor and critic
gradients, and a post-update checkpoint. A process exit code alone was not
accepted as evidence.

## Claim boundary

The discrete multi-seed experiment demonstrates long-horizon causal learning. The live Qwen/slime run demonstrates integration, gradients, checkpointing, and numerical correctness for one update; it does not reproduce GLM-5.2 benchmark gains.

## Artifact hashes

```json
{
  "e2e_audit": {
    "path": "results/modal/runs/20260717T191232Z_efd6e8a7e06b/e2e_audit.json",
    "sha256": "491799ccf40f8eaa859ed7bee088debd17d80c88624259977b3a543a67bb89ae"
  },
  "image_inspection": {
    "path": "results/modal/image_inspection.json",
    "sha256": "7ea77c889497b60b32d0cdf571d8ea5b8034cb45749db9a58ad8dd4cd19d3f63"
  },
  "latest_run": {
    "path": "results/modal/latest_run.json",
    "sha256": "ca9ae27fd2ecb6f38c9964d0a229f71f48a89e0421782b510b62c20eec62bd6d"
  },
  "long_horizon": {
    "path": "results/long_horizon_memory_chain.json",
    "sha256": "c8cabc53e994f8bb1d9038cf40d2c2099415523331efdb5c84dccc7933e61a5a"
  },
  "run_manifest": {
    "path": "results/modal/runs/20260717T191232Z_efd6e8a7e06b/run_manifest.json",
    "sha256": "14f97602c4ed8e0fc0041ecd0f1e04440ef3721cd1a4554d846b23d0d3922587"
  },
  "run_status": {
    "path": "results/modal/runs/20260717T191232Z_efd6e8a7e06b/status.json",
    "sha256": "bea028f213ea7df87d66994bc68c0048cf8a3152695928853fd1cb188ed01178"
  },
  "slime_compatibility": {
    "path": "results/slime_compatibility.json",
    "sha256": "bee13feb96e505dc0a59dcc8d4c0049efbb51dbf0efc2d5b817fe4ce73b9464a"
  },
  "train_log": {
    "path": "results/modal/runs/20260717T191232Z_efd6e8a7e06b/train.log",
    "sha256": "5e86786af0867447cc0aadc0b63d76776c7c09f616e72c67622e901a71b1ac52"
  }
}
```
