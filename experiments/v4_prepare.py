"""Rebuild the gated v4 training inputs from the public release without paid calls."""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from experiments.v4_gate import (
    DIM,
    MODEL,
    PREFIX,
    digest_file,
    encode_chunk,
    read_snapshot,
)

REVISION = "a2ef51eced2550ed3205bed590a66b9861c1867d"
REPORT = Path("results/v4_data.json")


def unpack(path, target, info):
    if digest_file(path) != info["parquet_sha256"]:
        raise ValueError("Unexpected v4 shard")
    tmp = target.with_suffix(".tmp")
    held = set()
    with tmp.open("w", encoding="utf-8") as f:
        for batch in pq.ParquetFile(path).iter_batches(1024):
            for row in batch.to_pylist():
                if row.pop("v4_dev"):
                    held.add(row["task_id"])
                print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)
    if digest_file(tmp) != info["gate"]["jsonl_sha256"] or len(held) != info["dev"]:
        raise ValueError("Unexpected v4 rows")
    tmp.replace(target)
    return held


def main():
    from sentence_transformers import SentenceTransformer

    from experiments.v3_train import synthetic_splits
    from experiments.v4_train import CK, POOL, SEED, V4, split_v4

    info = json.loads(REPORT.read_text())
    path = Path(
        hf_hub_download(
            "willalexm/instant-svm-tasks",
            "independent_v4/train-00000-of-00001.parquet",
            repo_type="dataset",
            revision=REVISION,
        )
    )
    V4.parent.mkdir(parents=True, exist_ok=True)
    CK.mkdir(parents=True, exist_ok=True)
    held = unpack(path, V4, info)
    rows, _ = read_snapshot(V4)
    v3, _ = synthetic_splits(POOL, SEED)
    _, dev = split_v4([r for _, r in rows], v3)
    if {r["task_id"] for r in dev} != held:
        raise ValueError("Development split mismatch")
    del v3
    target = CK / "v4_vectors.npy"
    tmp = target.with_suffix(".tmp")
    count = info["gate"]["n_passages"]
    encoder = SentenceTransformer(MODEL)
    x = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(count, DIM))
    start = 0
    for i in range(0, len(rows), 256):
        for vectors, _ in encode_chunk(encoder, rows[i : i + 256], 384):
            x[start : start + len(vectors)] = vectors
            start += len(vectors)
    if start != count:
        raise ValueError("Invalid passage count")
    x.flush()
    del x
    tmp.replace(target)
    manifest = {
        "model": MODEL,
        "prefix": PREFIX,
        "dim": DIM,
        "dtype": "float32",
        "n_tasks": len(rows),
        "n_passages": count,
        "jsonl_sha256": digest_file(V4),
        "vectors_sha256": digest_file(target),
    }
    target.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(manifest)


if __name__ == "__main__":
    main()
