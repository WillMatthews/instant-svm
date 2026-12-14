"""Offline checks for the paid generation ledger and shuffled audit."""

import json
import sqlite3
from unittest.mock import patch

import pytest

from instant_svm import audit_families as audit
from instant_svm import generate_families as gen


def test_truth_table_and_blind_review(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    cells = [[f"Sample {j} in cell {c}" for j in range(6)] for c in range(4)]
    rules = {name: [f"Rule {name} version {j}" for j in range(4)] for name in gen.RULES}
    obj = dict(zip(("neither", "a_only", "b_only", "both"), cells), rules=rules)
    (tmp_path / "gen0.json").write_text(json.dumps(obj))
    order = audit.shuffled(0, [t for cell in cells for t in cell])
    labels = [i // 6 for i in order]
    labels[order.index(0)] = 4
    review = {"labels": labels, "bad": ["a:1"]}
    (tmp_path / "audit0.json").write_text(json.dumps(review))
    family = {r["rule"]: r for r in audit.verified(0, "logs", "testing")}
    assert len(family) == 8
    assert len(family["a"]["descriptions"]) == 3
    assert set(family["a"]["positives"]) == set(family["not_a"]["hard_negatives"])
    assert set(family["a_only"]["positives"]) == set(cells[1])
    assert set(family["either"]["hard_negatives"]) == set(cells[0][1:])
    labels[order.index(1)] = labels[order.index(2)] = 4
    (tmp_path / "audit0.json").write_text(json.dumps(review))
    with pytest.raises(ValueError, match="sparse"):
        audit.verified(0, "logs", "testing")


def test_paid_call_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(gen, "ROOT", tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    gen.setup()
    with patch("urllib.request.urlopen", side_effect=TimeoutError) as network:
        with pytest.raises(TimeoutError):
            gen.request("a", "test", 100, 0.00015)
        gen.request("a", "test", 100, 0.00015)
        with pytest.raises(RuntimeError, match="budget"):
            gen.request("b", "test", 100, 0.00015)
        assert network.call_count == 1
    with sqlite3.connect(tmp_path / "usage.sqlite") as db:
        assert db.execute("SELECT cost FROM calls").fetchone()[0] == 1016
