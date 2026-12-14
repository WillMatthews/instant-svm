"""Rebuild from local reviewed rows and a score export, then make the v4 HF shard."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path("data/hf_dataset/v4")
RELEASE = ROOT / "release"
OUT = Path("data/v4.jsonl")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rebuild(source, scores, metadata, out):
    if digest(source) != metadata["input_sha256"]:
        raise ValueError("Wrong reviewed snapshot")
    tmp = out.with_suffix(".tmp")
    with source.open() as src, tmp.open("w") as dest:
        for line in src:
            row = json.loads(line)
            if row["task_id"] in scores:
                score = scores[row["task_id"]]
                if not metadata["threshold"] <= score <= 1:
                    raise ValueError("Invalid CV score")
                print(
                    json.dumps(
                        dict(row, cv_f1=score), ensure_ascii=False, allow_nan=False
                    ),
                    file=dest,
                )
    if digest(tmp) != metadata["jsonl_sha256"]:
        raise ValueError("Gated dataset checksum mismatch")
    tmp.replace(out)


def card(info):
    text = (ROOT.parent / "v3_eval/README.md").read_text()
    marker = "## Additional out-of-distribution evaluations"
    if text.count(marker) != 1 or "independent_v4" in text:
        raise ValueError("Unexpected previous card")
    before = "- config_name: genres_v3"
    config = """- config_name: independent_v4
  data_files:
  - split: train
    path: independent_v4/train-*.parquet
"""
    shortcut_path = Path("results/v4_shortcuts.json")
    warning = ""
    if shortcut_path.exists():
        metrics = read(shortcut_path)
        if metrics["independent_v4"]["tasks"] == info["tasks"]:
            warning = f"""
**Length bias.** Ranking by word count alone (longer first) yields mean within-task
ROC AUC {metrics["independent_v4"]["length_auc"]:.3f} on this release,
{metrics["genre-specific"]["length_auc"]:.3f} for genre-specific tasks and
{metrics["cross-genre"]["length_auc"]:.3f} for cross-genre tasks. Positive examples
tend to be longer. For a length-controlled subset, retain the same number of positives
and negatives at each word count within each task. Evaluate transfer on external data.
"""
    section = f"""## Standalone detectors (independent_v4)

Each of the {info["tasks"]:,} English tasks has its own passages. The collection contains
{info["positives"]:,} positives, {info["hard_negatives"]:,} related negatives and
{info["descriptions"]:,} instructions including the canonical wording. The default remains
`combined_v3`. Load this separate configuration with

```python
from datasets import load_dataset

v4 = load_dataset("willalexm/instant-svm-tasks", "independent_v4", split="train")
train = v4.filter(lambda row: not row["v4_dev"])
dev = v4.filter(lambda row: row["v4_dev"])
```

The {info["dev"]:,} rows with `v4_dev=True` were reserved for model selection. Exclude them
from training to reproduce the experiments. The other {info["train"]:,} rows are in the
order used for nested training subsets. Use `task_id` as the group identifier.

* `idea` is the first of 12–15 `descriptions`. Each rule has 20–30 `positives` and
  20–30 `hard_negatives`.
* `scope` distinguishes {info["scope"]["genre-specific"]:,} genre-specific tasks across
  {info["genres"]} genre labels from {info["scope"]["cross-genre"]:,} cross-genre tasks across
  {info["areas"]} subject areas. `domain`, `topic` and `axis` record generation prompts.
  The model sometimes departs from these suggestions.
* GPT-6 Luna drafted tasks. GPT-5.6 Luna saw shuffled passages without labels and
  checked alternative wordings. We removed disagreements, ambiguous examples and
  flagged rewrites. We checked normalized wording against other tasks and evaluation
  material. Related concepts and near duplicates may remain.
* `cv_f1` is five-fold linear SVM F1 within the task using frozen E5-base-v2 passage
  embeddings. The cutoff of 0.78 favors separable tasks. This is neither human
  validation nor an estimate of zero-shot accuracy. Expect synthetic style cues
  and occasional label errors.
{warning}

"""
    return text.replace(before, config + before, 1).replace(marker, section + marker)


def main():
    meta = read(ROOT / "v4_vectors.json")
    rebuild(Path("data/v4_reviewed.jsonl"), read(ROOT / "scores.json"), meta, OUT)
    dev = {
        r["task_id"]: r
        for r in map(json.loads, Path("data/v4_dev.jsonl").read_text().splitlines())
    }
    if len(dev) != min(512, max(1, round(meta["n_tasks"] * 0.03))):
        raise ValueError("Invalid dev size")
    rows = []
    with OUT.open() as src:
        for row in map(json.loads, src):
            key = row["task_id"]
            if key in dev and dev[key] != dict(row, family_id=key):
                raise ValueError("Dev content mismatch")
            rows.append(dict(row, v4_dev=key in dev))
    if len(rows) != meta["n_tasks"] or sum(r["v4_dev"] for r in rows) != len(dev):
        raise ValueError("Split mismatch")
    target = RELEASE / "independent_v4/train-00000-of-00001.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, target, compression="zstd", row_group_size=1024)
    if not table.equals(pq.read_table(target)):
        raise ValueError("Shard round trip failed")
    info = dict(
        tasks=len(rows),
        dev=len(dev),
        train=len(rows) - len(dev),
        scope=Counter(r["scope"] for r in rows),
        genres=len({r["domain"] for r in rows if r["scope"] == "genre-specific"}),
        areas=len({r["domain"] for r in rows if r["scope"] == "cross-genre"}),
        topics=len({r["topic"] for r in rows}),
        axes=len({r["axis"] for r in rows}),
        **{
            name: sum(len(r[name]) for r in rows)
            for name in ("positives", "hard_negatives", "descriptions")
        },
        gate=meta,
        review=read(ROOT / "review.json"),
        parquet_sha256=digest(target),
    )
    (RELEASE / "README.md").write_text(card(info))
    Path("results/v4_data.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    main()
