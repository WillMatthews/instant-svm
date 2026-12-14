"""Control for passage length by retaining equal class counts at each length."""

import json
from collections import defaultdict

import numpy as np

from experiments.v4_shortcuts import TOKEN
from experiments.v4_train import CK, DEV, POOL, SEED, digest, load_v4, split_v4


def match(task, rng):
    groups = defaultdict(lambda: [[], []])
    n = len(task["positives"])
    for i, text in enumerate(task["positives"] + task["hard_negatives"]):
        groups[len(TOKEN.findall(text.casefold()))][int(i >= n)].append(i)
    retained = [[], []]
    for pair in groups.values():
        take = min(map(len, pair))
        for dest, src in zip(retained, pair):
            dest.extend(rng.permutation(src)[:take])
    return retained[0] + retained[1]


def main():
    import torch

    from experiments.v3_train import run, synthetic_splits

    tasks, counts, vectors, meta = load_v4()
    v3, _ = synthetic_splits(POOL, SEED)
    train, dev = split_v4(tasks, v3)
    if list(map(json.loads, DEV.read_text().splitlines())) != dev:
        raise ValueError("Dev split differs")
    totals = counts.sum(1)
    offsets = np.cumsum(totals) - totals
    rng = np.random.default_rng(SEED)
    selected = []
    ids = []
    for i in train:
        keep = match(tasks[i], rng)
        if keep:
            selected.append(tasks[i])
            ids.append(offsets[i] + np.array(keep))
    n = np.array([len(x) // 2 for x in ids])
    table = np.zeros((len(ids), 2 * n.max()), dtype=np.int32)
    for i, indices in enumerate(ids):
        table[i, : len(indices)] = indices
    info = {
        "dev": digest(DEV),
        "v4": meta["jsonl_sha256"],
        "v4_tasks": len(ids),
        "passages": int(2 * n.sum()),
        "seed": SEED,
        "steps": 800,
    }
    print(info, flush=True)

    def pad(values):
        return np.concatenate((values[:8], values))

    # The first eight rows stand in for v3 and are all replaced with v4 draws.
    data = (
        selected[:8] + selected,
        8,
        pad(table),
        pad(np.column_stack((n, n))),
        torch.from_numpy(vectors).cuda(),
        None,
    )
    run("v4_matched", data, mix=1.0)
    (CK / "v4_matched.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
