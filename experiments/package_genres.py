"""Build and verify genres_v3 and the combined_v3 Hub default without paid calls."""

import csv
import io
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path
from statistics import median

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from instant_svm.audit_families import verified
from instant_svm.bench import load_heldout, load_ood5, load_ood40
from instant_svm.expand_genres import JOBS, ROOT
from instant_svm.generate_families import normalize
from instant_svm.genres import EXTRA_GROUPS, FORMATS, GROUPS

DATA = Path("data/hf_dataset")
SHARD = ROOT / "genres_v3/train-00000-of-00001.parquet"
OUTPUT = Path("data/genres_v3.jsonl")
PLACEHOLDER = re.compile(r"\b(?:property|criterion|predicate|condition|rule|attribute|feature) [AB]\b", re.I)


def previous():
    """All original raw texts, evaluated texts, first-release families and canonical prompts."""
    seen = {normalize(x) for t in load_heldout() + load_ood5() + load_ood40() for x in t["texts"]}
    prompts = set()
    for path in (DATA / "raw_v2.parquet", DATA / "families_v3/train-00000-of-00001.parquet"):
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=1024, columns=["positives", "hard_negatives", "idea"]
        ):
            for row in batch.to_pylist():
                prompts.add(normalize(row["idea"]))
                seen.update(map(normalize, row["positives"] + row["hard_negatives"]))
    return seen, prompts


def well_formed(genre, text):
    """Check the advertised syntax, without executing or resolving any data."""
    try:
        if genre == "JSON event records":
            return isinstance(json.loads(text), dict)
        if genre == "CSV rows with column headers":
            rows = list(csv.reader(io.StringIO(text), strict=True))
            return len(rows) == 2 and len(rows[0]) == len(rows[1]) >= 2 and all(rows[0])
        if genre == "YAML configuration snippets":
            return isinstance(yaml.safe_load(text), dict)
    except (ValueError, yaml.YAMLError, csv.Error, RecursionError):
        return False
    return True


def restrict_format(family):
    genre = family[0]["domain"]
    if genre not in FORMATS:
        return
    keep = {t for t in family[0]["positives"] + family[0]["hard_negatives"] if well_formed(genre, t)}
    for row in family:
        for key in ("positives", "hard_negatives"):
            row[key] = [t for t in row[key] if t in keep]
            if len(row[key]) < 4:
                raise ValueError("structured syntax")


def validate(family):
    if len(family) != 8 or len({r["family_id"] for r in family}) != 1:
        raise ValueError("incomplete family")
    sets = {row["rule"]: set(row["positives"]) for row in family}
    a, b = sets["a"], sets["b"]
    support = a | set(family[0]["hard_negatives"])
    expected = dict(
        a=a, b=b, not_a=support - a, not_b=support - b, both=a & b, either=a | b, a_only=a - b, b_only=b - a
    )
    if sets != expected:
        raise ValueError("truth table")
    instructions = set()
    for row in family:
        positives, negatives = row["positives"], row["hard_negatives"]
        if (
            set(negatives) != support - sets[row["rule"]]
            or len(positives) + len(negatives) != len(support)
            or min(len(positives), len(negatives)) < 4
        ):
            raise ValueError("partition")
        current = set(map(normalize, row["descriptions"]))
        if (
            row["idea"] != row["descriptions"][0]
            or len(current) < 2
            or instructions & current
            or any(PLACEHOLDER.search(d) for d in row["descriptions"])
        ):
            raise ValueError("ambiguous wording")
        instructions.update(current)
    if len(set(map(normalize, support))) != len(support):
        raise ValueError("duplicate example")
    return support


def collect():
    seen, prompts = previous()
    counts, rejected, reviewers = Counter(), Counter(), Counter()
    lengths = []
    examples = descriptions = multiline = 0
    SHARD.parent.mkdir(parents=True, exist_ok=True)
    template = pq.read_schema(DATA / "families_v3/train-00000-of-00001.parquet")
    chunk = []
    with pq.ParquetWriter(SHARD, template, compression="zstd") as writer, OUTPUT.open("w") as doc:
        for i, (genre, topic) in enumerate(JOBS):
            if not (ROOT / f"gen{i}.json").exists():
                continue
            try:
                family = verified(i, genre, topic, root=ROOT, check_genre=True)
                for row in family:
                    row["family_id"] = f"genre-{i:05}"
                restrict_format(family)
                support = validate(family)
            except FileNotFoundError:
                rejected["missing review"] += 1
                continue
            except (TypeError, KeyError, json.JSONDecodeError):
                rejected["malformed"] += 1
                continue
            except ValueError as exc:
                rejected[str(exc)] += 1
                continue
            keys = {normalize(row["idea"]) for row in family}
            textkeys = set(map(normalize, support))
            if textkeys & seen or prompts & keys:
                rejected["exact overlap after normalisation"] += 1
                continue
            seen.update(textkeys)
            prompts.update(keys)
            counts[genre] += 1
            reviewers["gpt-5.4-mini" if i < 100 else "gpt-5.6-luna"] += 1
            examples += len(support)
            lengths.extend(len(t.split()) for t in support)
            multiline += sum("\n" in t for t in support)
            descriptions += sum(len(r["descriptions"]) for r in family)
            for row in family:
                print(json.dumps(row, ensure_ascii=False), file=doc)
            chunk.extend(family)
            if len(chunk) >= 1024:
                writer.write_table(pa.Table.from_pylist(chunk, schema=template))
                chunk.clear()
        if chunk:
            writer.write_table(pa.Table.from_pylist(chunk, schema=template))

    with OUTPUT.open() as f:
        for batch in pq.ParquetFile(SHARD).iter_batches(batch_size=1024):
            entries = batch.to_pylist()
            for start in range(0, len(entries), 8):
                block = entries[start : start + 8]
                if block != [json.loads(next(f)) for _ in range(8)]:
                    raise ValueError("Parquet round trip")
                validate(block)
        if f.readline():
            raise ValueError("truncated Parquet")

    groups = {
        section: {genre: counts[genre] for genre in names.split("|")}
        for section, names in {**GROUPS, **EXTRA_GROUPS}.items()
    }
    n = sum(counts.values())
    return dict(
        families=n,
        genres=len(counts),
        rules=n * 8,
        unique_texts=examples,
        labels=examples * 8,
        descriptions=descriptions,
        multiline_texts=multiline,
        median_words=median(lengths),
        under_10_words=sum(i < 10 for i in lengths),
        over_30_words=sum(i > 30 for i in lengths),
        retained_by_reviewer=reviewers,
        rejected=rejected,
        families_by_genre=groups,
    )


def usage():
    with sqlite3.connect(ROOT / "usage.sqlite") as db:
        rows = db.execute("""SELECT CASE WHEN id LIKE 'gen%' THEN 'gpt-6-luna'
                       WHEN CAST(substr(id,6) AS INTEGER)<100 THEN 'gpt-5.4-mini'
                       ELSE 'gpt-5.6-luna' END,COUNT(*),SUM(p=0),SUM(p),SUM(c),
                       SUM(CASE WHEN p>0 THEN cost ELSE 0 END),SUM(cost) FROM calls GROUP BY 1""")
        return {
            model: dict(
                attempts=n,
                no_usage=unknown,
                input_tokens=p,
                output_tokens=c,
                estimated_usd=measured / 1e7,
                reserved_inclusive_usd=cap / 1e7,
            )
            for model, n, unknown, p, c, measured, cap in rows
        }


def card(stats):
    src = (DATA / "README.md").read_text()
    if "config_name: genres_v3" in src or src.count("\nconfigs:\n") != 1:
        raise ValueError("Unexpected base revision")
    if src.count("  default: true") != 1 or "- config_name: gated\n  default: true" not in src:
        raise ValueError("Expected gated as the previous default")
    src = src.replace("  default: true\n", "")
    src = src.replace("The older `gated` configuration remains the default and the released", "The released")
    src = src.replace("`gated` (default)", "`gated`")
    src = src.replace("## Usage", "## Usage for earlier configurations")
    src = src.replace(
        "configs:\n",
        """configs:
- config_name: combined_v3
  default: true
  data_files:
  - split: train
    path:
    - families_v3/train-*.parquet
    - genres_v3/train-*.parquet
- config_name: genres_v3
  data_files:
  - split: train
    path: genres_v3/train-*.parquet
""",
        1,
    )
    groups = "\n".join(
        f"| {group.capitalize()} | {sum(counts.values()):,} | {', '.join(counts)} |"
        for group, counts in stats["families_by_genre"].items()
    )
    body = f"""## Combined training data (default)

`combined_v3` loads both `families_v3` and `genres_v3` in one training split. It contains {33672 + stats["rules"]:,} rules across {4209 + stats["families"]:,} families and {60 + stats["genres"]} genre labels. Split by `family_id` to keep related rules together. For the previous default, explicitly select `gated`.

```python
from datasets import load_dataset

combined = load_dataset("willalexm/instant-svm-tasks", split="train")
```

## Additional genres (genres_v3)

This expansion adds **{stats["genres"]} new genre labels** across 26 groups. It contains {stats["families"]:,} families, {stats["rules"]:,} rules, {stats["unique_texts"]:,} distinct English texts, {stats["labels"]:,} rule–text labels and {stats["descriptions"]:,} descriptions. Each family shares its texts across eight related rules, using the same schema as `families_v3`. Each row's `domain` gives the genre. The `topic` field gives inspiration for the writing context and can be used loosely.

Split by `family_id` to keep related rules together. Hold out entire domains to measure transfer to new genres. These are synthetic writing prompts and genre labels, not a mutually exclusive taxonomy or independent human judgements.

GPT-6 Luna wrote the examples. GPT-5.4 mini reviewed the first 100 scheduled families and GPT-5.6 Luna reviewed the rest. After initial checks we added targeted prompts for CSV, JSON and YAML. Each reviewer saw shuffled texts without the proposed labels, checked the wording and assessed genre fit. We discarded disagreements and flagged descriptions, required four or more examples in each truth combination and at least two descriptions per rule, and dropped malformed families. We excluded normalised exact text matches with earlier families, raw v2 data and the project evaluations. This process cannot eliminate paraphrase overlap, systematic labelling errors or shortcuts. CSV specimens require a header and a matching row, JSON specimens must parse as objects, and YAML specimens must parse as mappings. Syntax checks do not establish semantic correctness.

| Genre group | Families | Genre labels |
|---|---:|---|
{groups}

"""
    if "## Shared rule families (v3)" not in src:
        raise ValueError("Missing families section")
    (ROOT / "README.md").write_text(
        src.replace("## Shared rule families (v3)", body + "## Shared rule families (v3)", 1)
    )


if __name__ == "__main__":
    stats = collect()
    stats["usage"] = usage()
    Path("results/genres_v3.json").write_text(json.dumps(stats, indent=2) + "\n")
    print({k: v for k, v in stats.items() if k != "families_by_genre"})
    card(stats)
