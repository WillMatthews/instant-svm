"""Build the new Hub configuration locally, preserving the previous card and datasets.

Usage: python experiments/package_families.py data/families_v3.jsonl data/hf_dataset/original.md
"""

import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def package(path, original):
    out = original.parent
    target = out / "families_v3"
    target.mkdir(exist_ok=True)
    shard = target / "train-00000-of-00001.parquet"
    total = prompts = texts = 0
    families, domains = set(), set()
    chunk = []
    with (
        path.open() as data,
        pq.ParquetWriter(
            shard, schema=pa.Table.from_pylist([json.loads(next(data))]).schema, compression="zstd"
        ) as writer,
    ):
        data.seek(0)
        for line in data:
            row = json.loads(line)
            domains.add(row["domain"])
            families.add(row["family_id"])
            prompts += len(row["descriptions"])
            texts += len(row["positives"]) + len(row["hard_negatives"])
            chunk.append(row)
            total += 1
            if len(chunk) == 1024:
                writer.write_table(pa.Table.from_pylist(chunk))
                chunk.clear()
        if chunk:
            writer.write_table(pa.Table.from_pylist(chunk))
    assert total == 8 * len(families) == pq.ParquetFile(shard).metadata.num_rows
    card = original.read_text()
    if "config_name: families_v3" in card or card.count("\nconfigs:\n") != 1:
        raise ValueError("Review the original card before updating")
    card = card.replace(
        "configs:\n",
        """configs:
- config_name: families_v3
  data_files:
  - split: train
    path: families_v3/train-*.parquet
""",
        1,
    )
    introduction = f"""## Shared rule families (v3)

The optional `families_v3` configuration contains **{total:,} rules in {len(families):,} families** across {len(domains)} English text genres.
There are {texts // 8:,} distinct texts, {texts:,} rule–text labels and {prompts:,} descriptions. Each family reuses the same texts for eight decisions. The older `gated` configuration remains the default and the released v2 weights are unchanged.

```python
from datasets import load_dataset

tasks = load_dataset("willalexm/instant-svm-tasks", "families_v3", split="train")
tasks.to_json("families_v3.jsonl", force_ascii=False)
```

Each row includes `family_id`, `domain` (genre), `topic`, `rule`, `idea` (first retained instruction), `descriptions`, `positives`, `hard_negatives` and `llm_model`.
Given two predicates `a` and `b`, the other six rules are `not_a`, `not_b`, `both`, `either` (inclusive), `a_only` and `b_only`.
The negative list contains every labelled nonmatch in the family, including easier cases.

**Split by family_id.** Random row splitting leaks examples. Avoid treating unlabelled texts as negatives for complement rules.
There are no fitted oracle weights for this configuration. Fit them using the desired training encoder.

GPT-6 Luna generated two predicates, four phrasings per rule and six texts per truth combination.
A second call to the same model saw shuffled texts without their proposed labels. It checked the two base predicates and flagged inconsistent descriptions.
We removed disputed examples and flagged descriptions, then required at least four examples per combination and two descriptions per rule.
The eight label sets follow from the retained truth table. Normalised exact text matches across families and against the project’s OOD and phrasing evaluations were excluded.
This automated check can miss shared model errors, near duplicates and generation shortcuts. There was no human adjudication or linear separability filter.
These tasks are for training and development. Do not treat them as independent real-world evaluation.

## Earlier configurations

"""
    card = card.replace("Each task has about 24", introduction + "Each task has about 24", 1)
    if introduction not in card:
        raise ValueError("Unexpected dataset card")
    (out / "README.md").write_text(card)
    print(
        {
            "families": len(families),
            "genres": len(domains),
            "texts": texts // 8,
            "labels": texts,
            "descriptions": prompts,
            "rules": total,
            "bytes": shard.stat().st_size,
        }
    )


if __name__ == "__main__":
    package(Path(sys.argv[1]), Path(sys.argv[2]))
