"""Measure warm passage scoring and task-array cache reads on CPU.

Run OPENBLAS_NUM_THREADS=1 python -m experiments.benchmark_cpu --output results/cpu.json
"""
import argparse
import io
import json
from pathlib import Path
from statistics import median
from timeit import repeat

import numpy as np

from instant_svm.bench import HypernetScorer, load_ood40
from instant_svm.model import GeneratedSVM


def time_ms(fn, calls):
    return median(repeat(fn, number=calls, repeat=7)) * 1000 / calls


def benchmark_scoring(rng):
    tasks = load_ood40()
    items = [(d, t["texts"]) for t in tasks for d in (t["canonical"], *t["phrasings"].values())]
    scorer = HypernetScorer.__new__(HypernetScorer)
    scorer._cache = {x: rng.standard_normal(768, dtype=np.float32) for t in tasks for x in t["texts"]}
    planes = [GeneratedSVM(rng.standard_normal(768, dtype=np.float32), 0., d) for d, _ in items]
    scorer.generate = lambda descriptions: planes

    def original():
        return [svm.score(scorer._embed(texts)) for svm, (_, texts) in zip(planes, items, strict=True)]

    def current():
        return scorer.score(items)

    for a, b in zip(original(), current(), strict=True):
        np.testing.assert_array_equal(a, b)
    return {"items": len(items), "old_ms": time_ms(original, 10), "new_ms": time_ms(current, 10)}


def benchmark_cache(rng):
    # Isolate task metadata. Passage embeddings and model loading are excluded.
    n = 1280
    weights = rng.standard_normal((n, 128), dtype=np.float32)
    ids = rng.integers(3840, size=(n, 24))
    pos, hard = ids[:, :12], ids[:, 12:]
    old, new = io.BytesIO(), io.BytesIO()
    arrays = {f"tr_{i}_{k}": x for k, matrix in [("pos", pos), ("hneg", hard), ("w", weights)]
              for i, x in enumerate(matrix)}
    np.savez_compressed(old, **arrays)
    offsets = np.arange(12, 12*n, 12)
    np.savez_compressed(new, tr_weights=weights, tr_pos=pos.ravel(), tr_hard=hard.ravel(),
                        tr_pos_offsets=offsets, tr_hard_offsets=offsets)

    def original():
        old.seek(0)
        with np.load(old) as f:
            return [(f[f"tr_{i}_pos"], f[f"tr_{i}_hneg"], f[f"tr_{i}_w"]) for i in range(n)]

    def current():
        new.seek(0)
        with np.load(new) as f:
            return list(zip(np.split(f["tr_pos"], f["tr_pos_offsets"]),
                            np.split(f["tr_hard"], f["tr_hard_offsets"]), f["tr_weights"], strict=True))

    for a, b in zip(original(), current(), strict=True):
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)
    return {"tasks": n, "old_bytes": old.getbuffer().nbytes, "new_bytes": new.getbuffer().nbytes,
            "old_ms": time_ms(original, 1), "new_ms": time_ms(current, 1)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    report = {"synthetic": True, "numpy": np.__version__, "warm_scoring": benchmark_scoring(rng),
              "in_memory_cache_read": benchmark_cache(rng)}
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(report)
