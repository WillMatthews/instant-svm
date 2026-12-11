"""Cap this process's share of a GPU that other jobs on the machine also use.

INSTANT_SVM_GPU_FRACTION (default 0.55, i.e. about 4.5 GB of an 8 GB card) bounds what the PyTorch
caching allocator may take. Set it to 1 when you have the card to yourself.
"""

from __future__ import annotations

import os


def limit_gpu(device: str | None = None) -> None:
    import torch

    if not torch.cuda.is_available() or (device is not None and not str(device).startswith("cuda")):
        return
    frac = float(os.environ.get("INSTANT_SVM_GPU_FRACTION", "0.55"))
    if frac < 1.0:
        torch.cuda.set_per_process_memory_fraction(frac, 0)
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        print(f"[gpu] capped at {frac:.0%} of {total:.1f} GiB (INSTANT_SVM_GPU_FRACTION)")
