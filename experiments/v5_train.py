"""Independent v5 training runs using the pinned v2, v3 and v4 snapshots.

python -m experiments.v5_train --prepare-only
python -u -m experiments.v5_train --mode mix --steps 800 1600 3200 6400
"""

import argparse
import json
import random
import re
from collections import Counter
from itertools import chain
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from experiments.v4_train import (
    BATCH,
    CK,
    DEV,
    DIM,
    POOL,
    SEED,
    class_counts,
    digest,
    join_indices,
    load_v4,
    split_v4,
    v3_cache,
    write,
)

LEGACY = Path("data/legacy.jsonl")
# Exact v3_prepare output from the pinned gated shard, after excluding the
# 200 phrasing tasks. Row order is essential to recover v2's validation set.
LEGACY_HASH = "06317722b1e19cc38fb9173b59cf0000657c139df8f5d2eb6b6755b9a15ff895"
CAL = Path("data/v5_cal.jsonl")
SPLIT = Path("data/v5_splits.json")
MODES = {"mix": (0.2, 0.55, 0.25), "rank": (0.2, 0.55, 0.25), "v3v4": (0, 0.75, 0.25)}


def immutable(path, text):
    """Parallel runs verify the shared snapshots instead of rewriting them."""
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise ValueError(f"Existing {path} differs from the expected v5 split")
        return
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as f:
        f.write(text)
    Path(f.name).replace(path)


def legacy_split(legacy):
    """Replay the original shuffled 90/10 split, retaining input order for training."""
    if any(r.get("heldout_phrasing_eval") for r in legacy):
        raise ValueError("Held-out phrasing tasks must be excluded by v3_prepare")
    shuffled = list(range(len(legacy)))
    random.Random(SEED).shuffle(shuffled)
    val = shuffled[: len(legacy) // 10]
    return np.sort(shuffled[len(val) :]), np.array(val)


def reserve(legacy, v3, v4, train4, size=512):
    """Reserve two equally sized calibration samples with no shared passages."""
    train2, val2 = legacy_split(legacy)

    def keys(t):
        return {
            re.sub(r"[\W_]+", "", s.casefold())
            for s in (t["descriptions"][0], *t["positives"], *t["hard_negatives"])
        }

    counts = Counter(k for t in chain(legacy, v4) for k in keys(t))
    for t in v3:
        for k in keys(t):
            if k in counts:
                counts[k] += 1
    rng = np.random.default_rng(SEED)

    def sample(tasks, allowed):
        chosen = []
        for i in rng.permutation(allowed):
            if all(counts[k] == 1 for k in keys(tasks[i])):
                chosen.append(int(i))
                if len(chosen) == size:
                    return chosen
        raise ValueError(f"Could not reserve {size} isolated calibration rules")

    cal2 = sample(legacy, val2)
    cal4 = sample(v4, train4)
    return train2, np.setdiff1d(train4, cal4, assume_unique=True), cal2, cal4


def prepare(legacy, v3, v4, hashes):
    """Freeze row IDs once. Subsequent modes consume the same authenticated inputs."""
    if SPLIT.exists():
        split = json.loads(SPLIT.read_text())
        if split["inputs"] != hashes or split["seed"] != SEED:
            raise ValueError("Existing v5 split has different inputs")
        dev4, cal2, cal4 = (split[k] for k in ("dev4", "cal2", "cal4"))
    else:
        eligible, dev = split_v4(v4, v3)
        by_id = {t["task_id"]: i for i, t in enumerate(v4)}
        dev4 = [by_id[t["task_id"]] for t in dev]
        _, _, cal2, cal4 = reserve(legacy, v3, v4, eligible)
        split = {
            "inputs": hashes,
            "seed": SEED,
            "dev4": dev4,
            "cal2": cal2,
            "cal4": cal4,
        }

    train2, val2 = legacy_split(legacy)
    if (
        any(len(set(ids)) != len(ids) or len(ids) != 512 for ids in (dev4, cal2, cal4))
        or not set(cal2).issubset(val2)
        or set(dev4).intersection(cal4)
        or min(dev4 + cal4) < 0
        or max(dev4 + cal4) >= len(v4)
    ):
        raise ValueError("Overlapping or invalid held-out indices")
    train4 = np.setdiff1d(np.arange(len(v4)), dev4 + cal4, assume_unique=True)
    dev = [dict(v4[i], family_id=v4[i]["task_id"]) for i in dev4]
    cal = []
    for source, tasks, indices in (("v2", legacy, cal2), ("v4", v4, cal4)):
        for i in indices:
            key = f"v2-{i:05d}" if source == "v2" else tasks[i]["task_id"]
            cal.append(dict(tasks[i], source=source, task_id=key, family_id=key))
    if len({t["family_id"] for t in cal + dev}) != len(cal) + len(dev):
        raise ValueError("Repeated development or calibration task ID")
    for path, rows in ((DEV, dev), (CAL, cal)):
        immutable(path, "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in rows))
    immutable(SPLIT, json.dumps(split, indent=2) + "\n")
    return train2, train4


def legacy_cache(tasks, hashes, dataset):
    path = CK / "v5_legacy.npz"
    if not path.exists():
        temp = path.with_suffix(".tmp.npz")
        dataset(tasks, temp)
        temp.replace(path)
    with np.load(path) as f:
        if (
            f["legacy"].item() != hashes["legacy"]
            or f["digest"].item() != hashes["v3"]
            or not np.array_equal(f["counts"], class_counts(tasks))
        ):
            raise ValueError("Incompatible v5_legacy.npz cache")
        return f["ids"], f["counts"], f["x"]


def combine(pool2, pool3, x4, counts4, train2, train4, device="cuda"):
    """Use only trainable row indices, keeping offsets into the original passage tables."""
    import torch

    ids2, counts2, x2 = pool2
    ids3, counts3, x3 = pool3
    counts = np.concatenate((counts2[train2], counts3))
    ids = np.zeros((len(counts), max(ids2.shape[1], ids3.shape[1])), dtype=np.int32)
    ids[: len(train2), : ids2.shape[1]] = ids2[train2]
    ids[len(train2) :, : ids3.shape[1]] = ids3 + len(x2)
    # A withheld v2 row might be wider than every retained v2 and v3 task.
    ids = ids[:, : counts.sum(1).max()]
    ids, counts = join_indices(ids, counts, len(x2) + len(x3), counts4, train4)
    vectors = torch.empty(
        (len(x2) + len(x3) + len(x4), DIM), dtype=torch.float32, device=device
    )
    offset = 0
    for arr in (x2, x3, x4):
        vectors[offset : offset + len(arr)].copy_(torch.from_numpy(arr))
        offset += len(arr)
    return ids, counts, vectors


def main():
    from experiments import v3_train

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default="mix")
    parser.add_argument("--steps", nargs="+", type=int, default=[800, 1600, 3200, 6400])
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Freeze splits without embedding or training",
    )
    parser.add_argument(
        "--force", action="store_true", help="Replace existing checkpoints in this run"
    )
    args = parser.parse_args()
    if min(args.steps) <= 0 or len(args.steps) != len(set(args.steps)):
        parser.error("Step counts must be distinct and positive")
    if digest(LEGACY) != LEGACY_HASH:
        raise ValueError(
            "Unexpected legacy JSONL or row order. Run the pinned experiments.v3_prepare."
        )
    legacy = v3_train.rows(LEGACY)
    v3, _ = v3_train.synthetic_splits(POOL, SEED)
    v4, counts4, x4, manifest = load_v4()
    hashes = {"legacy": LEGACY_HASH, "v3": digest(POOL), "v4": manifest["jsonl_sha256"]}
    train2, train4 = prepare(legacy, v3, v4, hashes)
    boundaries = len(train2), len(train2) + len(v3)
    sizes = [len(train2), len(v3), len(train4)]
    print("Training pools (v2/v3/v4)", sizes, flush=True)
    if args.prepare_only:
        return

    proportions = MODES[args.mode]
    ranking = args.mode == "rank"
    config = dict(
        **hashes,
        v2=digest(CK / "v2.pt"),
        vectors=manifest["vectors_sha256"],
        dev=digest(DEV),
        cal=digest(CAL),
        split=digest(SPLIT),
        seed=SEED,
        batch=BATCH,
        sizes=sizes,
        mode=args.mode,
        proportions=list(proportions),
        ranking=ranking,
    )
    pending = {}
    for steps in args.steps:
        name = f"v5_{args.mode}{steps:04d}"
        path = CK / (name + ".safetensors")
        meta = path.with_suffix(".json")
        info = dict(config, steps=steps)
        if path.exists() and not args.force:
            if not meta.exists() or json.loads(meta.read_text()) != info:
                raise ValueError(
                    f"Stale checkpoint {path}. Use a fresh directory or --force."
                )
            print("Already finished", name, flush=True)
            continue
        pending[name] = info
    if not pending:
        return

    pool2 = legacy_cache(legacy, hashes, v3_train.dataset)
    pool3 = v3_cache(v3, hashes["v3"], v3_train.embed)
    tasks = [
        {"descriptions": t["descriptions"]}
        for t in chain((legacy[i] for i in train2), v3, (v4[i] for i in train4))
    ]
    ids, counts, vectors = combine(pool2, pool3, x4, counts4, train2, train4)
    del pool2, pool3, x4, legacy, v3, v4
    data = (tasks, len(tasks), ids, counts, vectors, None)
    for name, info in pending.items():
        v3_train.run(
            name,
            data,
            steps=info["steps"],
            proportions=proportions,
            boundaries=boundaries,
            ranking=ranking,
        )
        write(CK / (name + ".json"), json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
