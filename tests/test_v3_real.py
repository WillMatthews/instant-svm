"""Sanity checks for shared supports, labels and attribution, without source downloads."""

import json
from collections import defaultdict
from pathlib import Path


def test_real_evaluation_integrity():
    root = Path(__file__).resolve().parents[1]
    seen = set()
    for filename, count in [("real", 10), ("informal", 6)]:
        families = defaultdict(dict)
        source = {}
        for line in (root / "evals" / f"v3_{filename}.jsonl").read_text().splitlines():
            r = json.loads(line)
            texts = r["positives"] + r["hard_negatives"] + r["easy_negatives"]
            assert len(texts) == len(set(texts)) == (40 if filename == "real" else 32)
            assert len(set(r["descriptions"])) == 3
            assert r["license"] and r["attribution"]
            if filename == "informal":
                assert len(set(r["source_message_ids"])) == len(texts)
            for text, url in zip(texts, r["source_urls"], strict=True):
                assert source.setdefault(text, url) == url
            family = families[r["family_id"]]
            assert family.setdefault("_all", set(texts)) == set(texts)
            family[r["rule"]] = set(r["positives"])
        assert len(families) == count
        for family in families.values():
            support = family.pop("_all")
            assert seen.isdisjoint(support)
            seen.update(support)
            if filename == "real":
                a, b = family["topic"], family["intent"]
                assert len(a) == len(b) == 20 and len(a & b) == 10
                assert family["not_topic"] == support - a
                assert family["not_intent"] == support - b
                assert family["both"] == a & b and family["either"] == a | b
                assert family["topic_only"] == a - b and family["intent_only"] == b - a
            else:
                assert len(family) == 4 and all(len(v) == 8 for v in family.values())
                assert set.union(*family.values()) == support
