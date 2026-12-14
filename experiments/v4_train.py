"""Matched v4 proportions and nested v4-only task counts, starting from released v2.

Run python -u -m experiments.v4_train after v3_prepare and v4_gate.
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

SEED = 42
BATCH = 96
STEPS = 800
RATIOS = (0, 25, 50, 75, 90, 100)
SIZES = (2000, 5000, 10000, 20000, 40000)
CK = Path("checkpoints")
POOL = Path("data/pool.jsonl")
V4 = Path("data/v4.jsonl")
DEV = Path("data/v4_dev.jsonl")
BASE = "intfloat/e5-base-v2"
DIM = 768


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def load_v4():
    path = CK / "v4_vectors.npy"
    manifest = json.loads(path.with_suffix(".json").read_text())
    if manifest["jsonl_sha256"] != digest(V4) or manifest["vectors_sha256"] != digest(
        path
    ):
        raise ValueError(
            "v4_gate manifest digest mismatch. Rebuild or transfer the complete snapshot."
        )
    with V4.open(encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f if line.strip()]
    if len(tasks) != manifest["n_tasks"] or len(tasks) < 2:
        raise ValueError("Incorrect or insufficient v4 task count")
    if len({t["task_id"] for t in tasks}) != len(tasks):
        raise ValueError("Duplicate v4 task IDs")
    for task in tasks:
        for key in ("descriptions", "positives", "hard_negatives"):
            values = task[key]
            if (
                not isinstance(values, list)
                or not values
                or not all(isinstance(s, str) and s.strip() for s in values)
            ):
                raise ValueError(f"Invalid {key} for {task['task_id']}")
    counts = class_counts(tasks)
    n = int(counts.sum())
    # Copy-on-write mapping makes the tensor view writable without altering the file.
    vectors = np.load(path, mmap_mode="c")
    if (
        manifest["model"] != BASE
        or manifest["dim"] != DIM
        or manifest["prefix"] != "passage: "
        or manifest["dtype"] != "float32"
        or manifest["n_passages"] != n
        or vectors.dtype != np.float32
        or vectors.shape != (n, DIM)
    ):
        raise ValueError("Expected one float32 E5-base-v2 vector per v4 passage")
    return tasks, counts, vectors, manifest


def class_counts(tasks):
    return np.array([[len(t["positives"]), len(t["hard_negatives"])] for t in tasks])


def split_v4(tasks, v3):
    """Keep the generated order for nested prefixes. Only isolated tasks can enter dev."""

    def keys(t):
        return {
            re.sub(r"[\W_]+", "", s.casefold())
            for s in (t["descriptions"][0], *t["positives"], *t["hard_negatives"])
        }

    count = min(512, max(1, round(0.03 * len(tasks))))
    seen = Counter(k for t in tasks for k in keys(t))
    # The same passage appears in several sibling rules, but the v3 pool only needs one scan.
    for t in v3:
        for k in keys(t):
            if k in seen:
                seen[k] += 1
    held = []
    for i in np.random.default_rng(SEED).permutation(len(tasks)):
        if all(seen[k] == 1 for k in keys(tasks[i])):
            held.append(int(i))
            if len(held) == count:
                break
    if len(held) < count:
        raise ValueError(
            f"Only {len(held)} isolated development tasks available, expected {count}"
        )
    train = np.ones(len(tasks), dtype=bool)
    train[held] = False
    return np.flatnonzero(train), [
        {**tasks[i], "family_id": tasks[i]["task_id"]} for i in held
    ]


def plans(available, ratios=RATIOS, sizes=SIZES):
    if any(not 0 <= r <= 100 for r in ratios) or any(s <= 0 for s in sizes):
        raise ValueError(
            "Ratios must be percentages in [0, 100] and sizes must be positive"
        )
    runs = {f"v4_mix{r:03d}": (r, available if r else 0) for r in ratios}
    for size in sizes:
        if size <= available:
            runs[f"v4_size{size}"] = (100, size)
        else:
            print(
                f"Skipping {size} tasks, only {available} v4 training tasks available",
                flush=True,
            )
    return runs


def scope_controls(tasks, train, size):
    """Select equal-sized, disjoint controls using positions within training only."""
    result = {}
    for scope, name in (
        ("genre-specific", "v4_specific"),
        ("cross-genre", "v4_general"),
    ):
        indices = [j for j, i in enumerate(train) if tasks[i]["scope"] == scope][:size]
        if len(indices) != size:
            raise ValueError(
                f"Need {size} training tasks in {scope}, found {len(indices)}"
            )
        result[name] = np.asarray(indices, dtype=int)
    return result


def v3_cache(tasks, pool_hash, embed):
    """Deduplicate the v3 training set once. No legacy v2 examples enter this cache."""
    path = CK / "v4_v3_train.npz"
    if not path.exists():
        lookup = {}
        counts = class_counts(tasks)
        ids = np.zeros((len(tasks), counts.sum(1).max()), np.int32)
        for i, t in enumerate(tasks):
            texts = t["positives"] + t["hard_negatives"]
            ids[i, : len(texts)] = [lookup.setdefault(s, len(lookup)) for s in texts]
        print(f"Embedding {len(lookup)} distinct v3 training passages", flush=True)
        temp = path.with_suffix(".tmp.npz")
        np.savez(temp, ids=ids, x=embed(list(lookup)), counts=counts, digest=pool_hash)
        temp.replace(path)
    with np.load(path) as f:
        if f["digest"].item() != pool_hash or not np.array_equal(
            f["counts"], class_counts(tasks)
        ):
            raise ValueError(f"Stale v3 cache. Move {path} aside before retrying.")
        return f["ids"], f["counts"], f["x"]


def join_indices(ids3, counts3, n_vectors3, counts4, train):
    """Map selected v4 rows to original offsets, including gaps left by held-out rows."""
    counts = np.concatenate((counts3, counts4[train]))
    totals = counts4.sum(1)
    offsets = np.cumsum(totals) - totals + n_vectors3
    ids = np.zeros((len(counts), counts.sum(1).max()), np.int32)
    ids[: len(ids3), : ids3.shape[1]] = ids3
    col = np.arange(ids.shape[1])
    ids[len(ids3) :] = np.where(
        col < totals[train, None], offsets[train, None] + col, 0
    )
    return ids, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ratios",
        nargs="*",
        type=int,
        default=RATIOS,
        help="v4 percentages, empty disables ratio runs",
    )
    parser.add_argument(
        "--sizes",
        nargs="*",
        type=int,
        default=SIZES,
        help="Nested v4-only task counts, empty disables size runs",
    )
    parser.add_argument(
        "--scope-size",
        type=int,
        default=0,
        help="Add two v4-only controls of this size, one per generation stream",
    )
    parser.add_argument("--steps", type=int, default=STEPS)
    prepare = parser.add_mutually_exclusive_group()
    prepare.add_argument(
        "--cache-v3-only",
        action="store_true",
        help="Precompute the v3 GPU embedding cache before the v4 gate finishes",
    )
    prepare.add_argument(
        "--prepare-only",
        action="store_true",
        help="Verify data, write dev rows and print plans without GPU use",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace existing checkpoints in the requested sweep",
    )
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")

    from experiments import v3_train

    v3, _ = v3_train.synthetic_splits(POOL, SEED)
    n = len(v3)
    if not n or n % 8 or v3_train.BATCH != BATCH:
        raise ValueError("Expected complete v3 families and batch size 96")
    if args.cache_v3_only:
        v3_cache(v3, digest(POOL), v3_train.embed)
        return
    tasks, counts4, x4, manifest = load_v4()
    train, dev = split_v4(tasks, v3)
    runs = plans(len(train), args.ratios, args.sizes)
    controls = scope_controls(tasks, train, args.scope_size) if args.scope_size else {}
    runs.update({k: (100, len(v)) for k, v in controls.items()})
    print(f"v3 train {n}, v4 train {len(train)}, v4 dev {len(dev)}", runs, flush=True)
    dev_text = "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in dev)
    if DEV.exists() and DEV.read_text(encoding="utf-8") != dev_text and not args.force:
        raise ValueError(
            "Existing dev split differs. Use a fresh workspace or rerun the entire sweep with --force."
        )
    write(DEV, dev_text)
    if args.prepare_only or not runs:
        return

    import torch

    config = {
        "v4": manifest["jsonl_sha256"],
        "vectors": manifest["vectors_sha256"],
        "v3": digest(POOL),
        "v2": digest(CK / "v2.pt"),
        "dev": digest(DEV),
        "seed": SEED,
        "steps": args.steps,
        "batch": BATCH,
    }
    pending = {}
    for name, (ratio, size) in runs.items():
        path = CK / (name + ".safetensors")
        meta = path.with_suffix(".json")
        info = dict(
            config, v4_percent=ratio, v4_tasks=size, v3_tasks=n if ratio < 100 else 0
        )
        if path.exists() and not args.force:
            if not meta.exists() or json.loads(meta.read_text()) != info:
                raise ValueError(
                    f"{path} does not match the requested run. Use a fresh workspace or --force."
                )
            print("Already finished", name, flush=True)
            continue
        pending[name] = info
    if not pending:
        return

    ids3, counts3, x3 = v3_cache(v3, config["v3"], v3_train.embed)
    if not controls.keys() & pending.keys():
        train = train[: max(info["v4_tasks"] for info in pending.values())]
    ids, counts = join_indices(ids3, counts3, len(x3), counts4, train)
    prompts = [{"descriptions": t["descriptions"]} for t in v3]
    prompts.extend({"descriptions": tasks[i]["descriptions"]} for i in train)
    del v3, tasks

    # Keep one passage table resident for the full sweep. Copy directly into the
    # destination to avoid a second corpus-sized allocation during concatenation.
    limit = int(counts4[: train[-1] + 1].sum()) if len(train) else 0
    vectors = torch.empty((len(x3) + limit, DIM), dtype=torch.float32, device="cuda")
    vectors[: len(x3)].copy_(torch.from_numpy(x3))
    vectors[len(x3) :].copy_(torch.from_numpy(x4[:limit]))
    del x3, x4
    for name, info in pending.items():
        end = n + info["v4_tasks"]
        if name in controls:
            chosen = np.concatenate((np.arange(n), n + controls[name]))
            data = (
                [prompts[i] for i in chosen],
                n,
                ids[chosen],
                counts[chosen],
                vectors,
                None,
            )
        else:
            data = (prompts[:end], n, ids[:end], counts[:end], vectors, None)
        v3_train.run(
            name, data, seed=SEED, steps=args.steps, mix=info["v4_percent"] / 100
        )
        write(CK / (name + ".json"), json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
