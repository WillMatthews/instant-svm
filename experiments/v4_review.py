"""Materialise verified, deduplicated independent detectors without paid calls."""

import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from instant_svm.bench import load_heldout, load_ood5, load_ood40, load_ood_v3
from instant_svm.generate_families import normalize
from instant_svm.v4_generate import GENERAL_START, JOBS, ROOT, unpack

OUT = Path("data/v4_reviewed.jsonl")


def exclude():
    tasks = load_heldout() + load_ood5() + load_ood40()
    for suite in load_ood_v3().values():
        tasks.extend(suite)
    seen = {
        normalize(x)
        for task in tasks
        for x in task["texts"] + [task["canonical"], *task["phrasings"].values()]
    }
    for path in (
        ROOT.parent / "raw_v2.parquet",
        ROOT.parent / "families_v3/train-00000-of-00001.parquet",
        ROOT.parent / "expansion/genres_v3/train-00000-of-00001.parquet",
    ):
        for batch in pq.ParquetFile(path).iter_batches(
            2048, columns=["positives", "hard_negatives", "descriptions"]
        ):
            for r in batch.to_pylist():
                seen.update(
                    normalize(t)
                    for t in r["positives"]
                    + r["hard_negatives"]
                    + [r["descriptions"][0]]
                )
    return seen


def indices(value, lo, hi):
    if type(value) is int:
        value = [value]
    if not isinstance(value, list) or any(
        type(j) is not int or not lo <= j <= hi for j in value
    ):
        raise ValueError("invalid audit index")
    return set(value)


def checked(i, raw, audit, seen):
    if audit["ok"] is not True:
        raise ValueError("genre or quality")
    desc, labels = unpack(i, raw)
    yes = indices(audit["yes"], 1, len(labels))
    unsure = indices(audit["unsure"], 1, len(labels))
    bad = indices(audit["bad"], 101, 99 + len(desc))
    if normalize(desc[0]) in seen:
        raise ValueError("duplicate prompt")
    wordings = {}
    for j, t in enumerate(desc, 100):
        key = normalize(t)
        if j not in bad and key not in seen:
            wordings.setdefault(key, t)
    if len(wordings) < 12:
        raise ValueError("few instructions")
    classes = [[], []]
    used = set(wordings)
    for j, (text, positive) in enumerate(labels, 1):
        key = normalize(text)
        if j in unsure or (j in yes) != positive or key in used or key in seen:
            continue
        classes[positive].append(text)
        used.add(key)
    if min(map(len, classes)) < 20:
        raise ValueError("few examples")
    genre, topic, axis = JOBS[i]
    seen.update(used)
    return {
        "task_id": f"v4-{i:05}",
        "scope": "cross-genre" if i >= GENERAL_START else "genre-specific",
        "domain": genre,
        "topic": topic,
        "axis": axis,
        "idea": desc[0],
        "descriptions": list(wordings.values())[:15],
        "positives": classes[1],
        "hard_negatives": classes[0],
    }


def usage():
    with sqlite3.connect(ROOT / "usage.sqlite", timeout=60) as db:
        data = db.execute("""SELECT substr(id,1,3), count(*),sum(p=0),sum(p),sum(c),
            sum(cost*(p>0)),sum(cost) FROM calls GROUP BY 1""")
        return {
            k: {
                "attempts": n,
                "missing_usage": missing,
                "input_tokens": p,
                "output_tokens": c,
                "estimated_usd": actual / 1e7,
                "reserved_inclusive_usd": budget / 1e7,
            }
            for k, n, missing, p, c, actual, budget in data
        }


def main():
    seen = exclude()
    rejected = Counter()
    counts = Counter()
    ids = sorted(int(path.stem[3:]) for path in ROOT.glob("gen*.json"))
    # Interleave both generation streams before sampling nested training prefixes.
    ids.sort(key=lambda i: hashlib.sha256(f"v4-{i:05}".encode()).digest())
    temp = OUT.with_suffix(".tmp")
    with temp.open("w") as f:
        for i in ids:
            if i < 100:
                rejected["pilot"] += 1
                continue
            try:
                row = checked(
                    i,
                    json.loads((ROOT / f"gen{i}.json").read_text()),
                    json.loads((ROOT / f"audit{i}.json").read_text()),
                    seen,
                )
            except FileNotFoundError:
                rejected["no review"] += 1
                continue
            except (KeyError, TypeError, json.JSONDecodeError):
                rejected["malformed"] += 1
                continue
            except ValueError as exc:
                rejected[str(exc)] += 1
                continue
            counts[row["domain"]] += 1
            print(json.dumps(row, ensure_ascii=False), file=f)
    temp.replace(OUT)
    info = {
        "generated_files": len(ids),
        "eligible": sum(counts.values()),
        "genres": len(counts),
        "rejected": dict(rejected),
        "usage": usage(),
    }
    (ROOT / "review.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    main()
