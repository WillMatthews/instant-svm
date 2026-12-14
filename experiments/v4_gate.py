"""Quality-gate independent v4 tasks using frozen E5 embeddings and v2's CV recipe.

    python -u -m experiments.v4_gate
    python -u -m experiments.v4_gate --follow --done data/v4_reviewed.done

In follow mode, replace the input JSONL atomically and create the marker after
the final snapshot. A content-addressed SQLite cache survives interruption and
reordering. Only the final snapshot determines output membership and order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np

MODEL = "intfloat/e5-base-v2"
DIM = 768
PREFIX = "passage: "
# Bump on any change to the embedding or scoring recipe.
CACHE_VERSION = f"{MODEL}|{PREFIX}|float32|v2-svc-1"


@lru_cache(maxsize=128)
def folds(n_pos, n_neg):
    from sklearn.model_selection import StratifiedKFold

    y = np.arange(n_pos + n_neg) < n_pos
    y = y.astype(int)
    splitter = StratifiedKFold(
        n_splits=min(5, n_pos, n_neg), shuffle=True, random_state=42
    )
    return y, list(splitter.split(y, y))


def score_task(item):
    from sklearn.metrics import f1_score
    from sklearn.svm import LinearSVC

    x, n_pos = item
    y, splits = folds(n_pos, len(x) - n_pos)
    pred = np.empty_like(y)
    for train, val in splits:
        clf = LinearSVC(
            C=1.0, class_weight="balanced", dual="auto", max_iter=3000, random_state=42
        )
        clf.fit(x[train], y[train])
        pred[val] = clf.predict(x[val])
    return float(f1_score(y, pred, zero_division=0))


def read_snapshot(path):
    rows, ids = [], set()
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for line in f:
            digest.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            task_id = row["task_id"]
            if task_id in ids:
                raise ValueError(f"Duplicate task_id {task_id}")
            ids.add(task_id)
            pos, neg = row["positives"], row["hard_negatives"]
            if min(len(pos), len(neg)) < 3:
                continue  # Same minimum as quality_gate_records_batched.
            texts = pos + neg
            if any(not isinstance(t, str) or not t.strip() for t in texts) or len(
                set(texts)
            ) != len(texts):
                raise ValueError(f"Blank or repeated passage in {task_id}")
            content = json.dumps([CACHE_VERSION, task_id, pos, neg], ensure_ascii=False)
            rows.append((hashlib.sha256(content.encode()).digest(), row))
    return rows, digest.hexdigest()


def encode_chunk(encoder, rows, batch_size):
    lookup = {}
    tasks = []
    for _, row in rows:
        pos = row["positives"]
        ids = [lookup.setdefault(t, len(lookup)) for t in pos + row["hard_negatives"]]
        tasks.append((ids, len(pos)))
    x = np.asarray(
        encoder.encode(
            [PREFIX + text for text in lookup],
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        ),
        dtype=np.float32,
    )
    if x.shape != (len(lookup), DIM) or not np.allclose(
        np.linalg.norm(x, axis=1), 1.0, atol=1e-4
    ):
        raise ValueError("Expected finite, normalized E5 passage embeddings")
    return [(x[ids], n_pos) for ids, n_pos in tasks]


def gate_missing(db, pool, encoder, rows, args):
    # No GPU calls in workers. Score one chunk on CPUs during the next encode.
    pending = None

    def commit(chunk, items, scores):
        results = [
            (key, score, x.tobytes())
            for (key, _), (x, _), score in zip(chunk, items, scores, strict=True)
        ]
        with db:
            db.executemany("INSERT OR REPLACE INTO gate VALUES (?,?,?)", results)
        print(
            f"Cached {len(results)} tasks, {sum(s >= args.threshold for _, s, _ in results)} passed",
            flush=True,
        )

    for i in range(0, len(rows), args.chunk_size):
        chunk = rows[i : i + args.chunk_size]
        items = encode_chunk(encoder, chunk, args.batch_size)
        if pending is not None:
            commit(*pending)
        pending = chunk, items, pool.map(score_task, items, chunksize=8)
    if pending is not None:
        commit(*pending)


def digest_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def publish(db, rows, input_digest, args):
    scores = dict(db.execute("SELECT task_key, f1 FROM gate"))
    kept = [(k, r) for k, r in rows if scores[k] >= args.threshold]
    if not kept:
        raise ValueError("No tasks passed the quality gate")
    n = sum(len(r["positives"]) + len(r["hard_negatives"]) for _, r in kept)
    output, vectors = args.output, args.vectors
    manifest = vectors.with_suffix(".json")
    for path in (output, vectors):
        path.parent.mkdir(parents=True, exist_ok=True)
    out_tmp, vec_tmp, meta_tmp = [
        p.with_suffix(p.suffix + ".tmp") for p in (output, vectors, manifest)
    ]
    matrix = np.lib.format.open_memmap(
        vec_tmp, mode="w+", shape=(n, DIM), dtype=np.float32
    )
    offset = 0
    with out_tmp.open("w", encoding="utf-8") as f:
        for k, row in kept:
            size = len(row["positives"]) + len(row["hard_negatives"])
            (blob,) = db.execute(
                "SELECT vectors FROM gate WHERE task_key=?", (k,)
            ).fetchone()
            matrix[offset : offset + size] = np.frombuffer(blob, np.float32).reshape(
                size, DIM
            )
            offset += size
            print(
                json.dumps(
                    dict(row, cv_f1=scores[k]), ensure_ascii=False, allow_nan=False
                ),
                file=f,
            )
    matrix.flush()
    del matrix
    metadata = {
        "model": MODEL,
        "dim": DIM,
        "dtype": "float32",
        "prefix": PREFIX,
        "threshold": args.threshold,
        "n_eligible": len(rows),
        "n_tasks": len(kept),
        "n_passages": n,
        "mean_cv_f1": float(np.mean([scores[k] for k, _ in rows])),
        "input_sha256": input_digest,
        "jsonl_sha256": digest_file(out_tmp),
        "vectors_sha256": digest_file(vec_tmp),
    }
    if digest_file(args.input) != input_digest:
        raise RuntimeError("Input changed during finalization. Rerun to resume.")
    meta_tmp.write_text(json.dumps(metadata, indent=2) + "\n")
    # A consumer verifies both digests against the manifest, which is committed last.
    vec_tmp.replace(vectors)
    out_tmp.replace(output)
    meta_tmp.replace(manifest)
    print(json.dumps(metadata), flush=True)


def run(args, encoder=None):
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    # Worker processes perform many small fits. Keep BLAS from oversubscribing the host.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    db = sqlite3.connect(args.cache)
    try:
        db.execute(
            "CREATE TABLE IF NOT EXISTS gate(task_key BLOB PRIMARY KEY, f1 REAL, vectors BLOB)"
        )
        previous = None
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=get_context("spawn")
        ) as pool:
            while True:
                final = not args.follow or args.done.exists()
                if final or args.input.exists():
                    stat = args.input.stat()
                    state = stat.st_ino, stat.st_size, stat.st_mtime_ns
                    if final or state != previous:
                        previous = state
                        rows, digest = read_snapshot(args.input)
                        known = {k for (k,) in db.execute("SELECT task_key FROM gate")}
                        missing = [(k, r) for k, r in rows if k not in known]
                        print(
                            f"{len(rows)} eligible, {len(missing)} uncached, final={final}",
                            flush=True,
                        )
                        if missing:
                            if encoder is None:
                                from sentence_transformers import SentenceTransformer

                                encoder = SentenceTransformer(MODEL, device=args.device)
                            gate_missing(db, pool, encoder, missing, args)
                        if final:
                            publish(db, rows, digest, args)
                            return
                time.sleep(args.poll)
    finally:
        db.close()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", type=Path, default=Path("data/v4_reviewed.jsonl"))
    ap.add_argument("--output", type=Path, default=Path("data/v4.jsonl"))
    ap.add_argument("--vectors", type=Path, default=Path("checkpoints/v4_vectors.npy"))
    ap.add_argument(
        "--cache", type=Path, default=Path(".cache_multitask/v4_gate.sqlite")
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk-size", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=384)
    ap.add_argument("--threshold", type=float, default=0.78)
    ap.add_argument("--follow", action="store_true")
    ap.add_argument("--done", type=Path, default=Path("data/v4_reviewed.done"))
    ap.add_argument("--poll", type=float, default=5)
    args = ap.parse_args(argv)
    if (
        min(args.workers, args.batch_size, args.chunk_size, args.poll) <= 0
        or not 0 <= args.threshold <= 1
    ):
        ap.error("Expected positive sizes and poll interval and threshold in [0, 1]")
    return args


if __name__ == "__main__":
    run(parse_args())
