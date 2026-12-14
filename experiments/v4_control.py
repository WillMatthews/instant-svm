"""Continue v2 on its own non-held-out pool for a matched-update control."""

import numpy as np
import torch

from experiments.v3_train import CK, dataset, rows, run


def main():
    tasks = rows("data/legacy.jsonl")
    path = CK / "v4_legacy.npz"
    dataset(tasks, path)
    with np.load(path) as cache:
        # Match the v4-only RNG schedule. The first eight rows are never sampled
        # after run() replaces all primary draws with secondary draws.
        def padded(key):
            values = cache[key]
            return np.concatenate((values[:8], values))

        data = (
            tasks[:8] + tasks,
            8,
            padded("ids"),
            padded("counts"),
            torch.from_numpy(cache["x"]).cuda(),
            None,
        )
        run("v4_legacy", data, mix=1.0)


if __name__ == "__main__":
    main()
