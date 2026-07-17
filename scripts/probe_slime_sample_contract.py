#!/usr/bin/env python3
"""Runtime probe using slime's real Sample class without importing CUDA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import types


def install_lightweight_torch_stubs() -> None:
    class Tensor:
        pass

    class DType:
        pass

    class Device:
        pass

    class Size:
        pass

    torch = types.ModuleType("torch")
    torch.Tensor = Tensor
    torch.dtype = DType
    torch.device = Device
    torch.Size = Size
    torch.is_tensor = lambda value: False
    sys.modules["torch"] = torch

    misc = types.ModuleType("slime.utils.misc")
    misc.decode_int32_meta_array = lambda *args, **kwargs: None
    sys.modules["slime.utils.misc"] = misc


class Tokenizer:
    def decode(self, token_ids, skip_special_tokens=False):
        return " ".join(str(token) for token in token_ids)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slime-root", type=Path, required=True)
    parser.add_argument("--repro-root", type=Path, required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(args.slime_root), str(args.repro_root), str(args.repro_root / "src")]
    install_lightweight_torch_stubs()

    from slime.utils.types import Sample
    from integrations.slime.rollout import _new_segment, validate_compact_samples

    base = Sample(index=7, prompt="prompt", metadata={"task_id": "probe"})
    segments = []
    for order, kind in enumerate(("execution", "summary", "execution")):
        segment = _new_segment(
            base,
            prompt_ids=[1, 2, 3],
            tokenizer=Tokenizer(),
            rollout_id=7,
            segment_order=order,
            segment_kind=kind,
        )
        segment.append_response_tokens(
            tokens=[10 + order],
            log_probs=[-0.1],
            trainable=True,
            text=kind,
            update_terminal_info=False,
        )
        if kind == "execution":
            segment.append_response_tokens(
                tokens=[20 + order],
                trainable=False,
                text="observation",
                update_terminal_info=False,
            )
        segment.reward = 1.0
        segment.status = Sample.Status.COMPLETED
        segments.append(segment)

    validate_compact_samples(segments)
    print(
        json.dumps(
            {
                "passed": True,
                "sample_class": f"{Sample.__module__}.{Sample.__name__}",
                "segments": len(segments),
                "rollout_ids": [segment.rollout_id for segment in segments],
                "sample_indices": [segment.index for segment in segments],
                "loss_masks": [segment.loss_mask for segment in segments],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
