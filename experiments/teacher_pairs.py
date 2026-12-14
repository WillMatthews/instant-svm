"""Measure the share of canonical training pairs retained by --teacher-filter.

Usage: python experiments/teacher_pairs.py data/families_pilot.jsonl checkpoints/teacher_pilot.npz
"""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def summarize(path: Path, cache: Path) -> dict:
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    with np.load(cache, allow_pickle=False) as data:
        if digest != data["sha256"].item():
            raise ValueError("The teacher cache belongs to a different dataset")
        ids, offsets, scores = data["task_ids"], data["offsets"], data["scores"]
    # Family pilot corpora have no held-out phrasing rows, so task indices
    # equal JSONL positions. The embedding loader deduplicates within classes.
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if any(r.get("heldout_phrasing_eval") or "rule" not in r for r in rows):
        raise ValueError("Expected the standalone family pilot file")
    correct, total = Counter(), Counter()
    for i, task in enumerate(ids):
        row = rows[int(task.removeprefix("synth:"))]
        n = len({x.strip() for x in row["positives"]})
        values = scores[offsets[i]:offsets[i + 1]]
        pairs = values[:n, None] > values[None, n:]
        for key in (row["rule"], "overall"):
            correct[key] += int(pairs.sum())
            total[key] += pairs.size
    return {"sha256": digest, "training_rules": len(ids), "pairs": {
        key: {"retained": correct[key], "total": n, "fraction": correct[key] / n}
        for key, n in total.items()
    }}


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
