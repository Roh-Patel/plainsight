"""Torch device for retrieval and indexing (T28, D074): the GPU when there is one, else the CPU.

PLAINSIGHT_DEVICE=cpu or cuda overrides the choice. The evaluated runs used cuda with fp16 models;
on the CPU models run in fp32, so scores can differ slightly from the evaluated system."""
import os

import torch


def device() -> str:
    d = os.environ.get("PLAINSIGHT_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    if d not in ("cuda", "cpu"):
        raise ValueError(f"PLAINSIGHT_DEVICE must be cuda or cpu, not {d!r}")
    return d


def use_fp16() -> bool:
    return device() == "cuda"
