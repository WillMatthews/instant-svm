"""Offline content checks for the test-only challenge."""

import json
import re
from collections import Counter

import pytest

from experiments.v3_challenge import (
    FIELDS,
    OUTPUT,
    ROOT,
    check_overlap,
    encode,
    normalize,
    render,
)
from tasks_data import TASKS


def test_fixed_release():
    rows = render()
    assert OUTPUT.read_text(encoding="utf-8") == encode(rows)
    assert (
        len(rows)
        == len({r["task_id"] for r in rows})
        == len({r["family_id"] for r in rows})
        == 60
    )
    assert sorted(Counter(r["domain"] for r in rows).values()) == [10] * 6
    for row in rows:
        assert [len(row[key]) for key in FIELDS] == [3, 6, 4, 2]
        assert row["descriptions"][1].endswith("?")
    assert len({normalize(s) for r in rows for k in FIELDS for s in r[k]}) == 900


def test_no_evaluation_overlap():
    rows = render()
    check_overlap(
        rows,
        [
            *sorted((ROOT / "evals/ood_v2").glob("part_*.json")),
            ROOT / "evals/phrasings_heldout.jsonl",
        ],
    )
    phr = json.loads((ROOT / "evals/phrasings_ood.json").read_text(encoding="utf-8"))
    seen = {normalize(s) for r in rows for k in FIELDS for s in r[k]}
    for t in TASKS:
        texts = [
            t.description,
            *phr[t.name].values(),
            *t.positives,
            *t.hard_negatives,
            *t.easy_negatives,
        ]
        assert seen.isdisjoint(normalize(text) for text in texts)


def test_cross_label_leakage_is_detected(tmp_path):
    rows = render()
    duplicate = rows[0]["positives"][0].swapcase() + "!"
    path = tmp_path / "example.jsonl"
    path.write_text(json.dumps({"positives": [], "hard_negatives": [duplicate]}))
    with pytest.raises(ValueError, match="Overlap"):
        check_overlap(rows, [path])


def test_machine_checkable_labels():
    rules = {
        "ends_in_five": r"\bref(?:erence)?\.?\s+(?:(?:code|number)\s+)?(?:is\s+)?\d*5\b",
        "quoted_question": r"“[^”]*\?”",
        "ingredient_measure": r"\b(?:\d+(?:\.\d+)?)\s*(?:g|kg|kilogram|grams|lb|oz)\b(?:\s+[a-z]+){0,2}\s+flour\b|flour\s*[,•(]\s*\d+(?:\.\d+)?\s*(?:g|kg|kilogram|grams|lb|oz)\b",
    }
    for row in render():
        if row["task_id"] not in rules:
            continue
        pattern = re.compile(rules[row["task_id"]], re.IGNORECASE)
        for label in ("positives", "hard_negatives", "easy_negatives"):
            for text in row[label]:
                assert bool(pattern.search(text)) == (label == "positives"), text
