"""Measure how easily two simple shortcuts can rank task positives above near misses."""

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path("data/hf_dataset")
TOKEN = re.compile(r"\w+")


def auc(pos, neg):
    margin = np.subtract.outer(pos, neg)
    return float((np.sum(margin > 0) + 0.5 * np.sum(margin == 0)) / margin.size)


def shortcuts(row):
    query = set(TOKEN.findall(row["descriptions"][0].casefold()))

    def scores(text):
        tokens = TOKEN.findall(text.casefold())
        vocabulary = set(tokens)
        return len(tokens), len(vocabulary & query) / max(1, len(vocabulary | query))

    pos, neg = (
        np.asarray([scores(t) for t in row[k]]) for k in ("positives", "hard_negatives")
    )
    return (
        pos[:, 0].mean(),
        neg[:, 0].mean(),
        auc(pos[:, 0], neg[:, 0]),
        auc(pos[:, 1], neg[:, 1]),
    )


def main():
    groups = defaultdict(list)
    for name, path in (
        ("raw_v2", ROOT / "raw_v2.parquet"),
        ("combined_v3", ROOT / "families_v3/train-00000-of-00001.parquet"),
        ("combined_v3", ROOT / "expansion/genres_v3/train-00000-of-00001.parquet"),
        (
            "independent_v4",
            ROOT / "v4/release/independent_v4/train-00000-of-00001.parquet",
        ),
    ):
        for batch in pq.ParquetFile(path).iter_batches(1024):
            for row in batch.to_pylist():
                result = shortcuts(row)
                groups[name].append(result)
                if name == "independent_v4":
                    groups[row["scope"]].append(result)
    out = {}
    for key, values in groups.items():
        pos, neg, length, lexical = np.mean(values, axis=0)
        out[key] = {
            "tasks": len(values),
            "positive_words": pos,
            "negative_words": neg,
            "length_auc": length,
            "jaccard_auc": lexical,
        }
    print(out)
    Path("results/v4_shortcuts.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
