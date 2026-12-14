"""Offline tests. Never call the API or use a real key."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from experiments.package_v4 import digest, rebuild
from experiments.v4_review import checked
from instant_svm import generate_families as gen
from instant_svm import v4_generate as v4


def test_shared_budget_and_missing_usage(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    gen.setup(tmp_path)

    def offline(_):
        raise TimeoutError

    def reserve(i):
        try:
            gen.request(str(i), "draft", 100, 0.00022, root=tmp_path, transport=offline)
        except RuntimeError as e:
            assert "budget" in str(e)
            return False
        except TimeoutError:
            return True
        pytest.fail("Expected timeout or budget limit")

    with ThreadPoolExecutor(6) as pool:
        assert sum(pool.map(reserve, range(10))) == 2
    with sqlite3.connect(tmp_path / "usage.sqlite") as db:
        assert db.execute("SELECT SUM(cost),SUM(p) FROM calls").fetchone() == (2034, 0)
    with pytest.raises(ValueError, match="Budget"):
        v4.run(1, 1, 25.01)


def test_duplicate_call_and_reconciliation(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    gen.setup(tmp_path)

    def offline(req):
        assert json.loads(req.data)["response_format"]["type"] == "json_schema"
        return {
            "usage": {"prompt_tokens": 100, "completion_tokens": 60},
            "choices": [{"message": {"content": "{}"}}],
        }

    gen.request(
        "gen1", "msg", 100, 1, root=tmp_path, transport=offline, schema=v4.schema()
    )
    gen.request(
        "gen1",
        "msg",
        100,
        1,
        root=tmp_path,
        transport=lambda _: pytest.fail("duplicate request"),
    )
    with sqlite3.connect(tmp_path / "usage.sqlite") as db:
        assert db.execute("SELECT cost,p,c FROM calls").fetchone() == (400, 100, 60)


@pytest.mark.parametrize("i", [1603, v4.GENERAL_START])
def test_blind_review(i):
    raw = {k: [f"{k} {j}" for j in range(n)] for k, n in zip("dpn", (15, 23, 23))}
    _, labels = v4.unpack(i, raw)
    yes = [j for j, (_, y) in enumerate(labels, 1) if y]
    review = {"ok": True, "yes": yes[1:], "unsure": [yes[1]], "bad": [101]}
    seen = {"n0"}
    row = checked(i, raw, review, seen)
    assert len(row["positives"]) == 21 and len(row["hard_negatives"]) == 22
    assert "d 1" not in row["descriptions"] and row["idea"] == "d 0"
    assert (row["scope"] == "cross-genre") == (i == v4.GENERAL_START)
    with pytest.raises(ValueError, match="duplicate prompt"):
        checked(i, raw, review, seen)
    with pytest.raises(ValueError, match="invalid audit index"):
        checked(i, raw, dict(review, bad=[1]), set())


def test_reconstruct_only_verified_rows(tmp_path):
    source = tmp_path / "review"
    target = tmp_path / "gated"
    source.write_text('{"task_id": "a"}\n{"task_id": "b"}\n')
    target.write_text('{"task_id": "b", "cv_f1": 0.9}\n')
    meta = {
        "input_sha256": digest(source),
        "jsonl_sha256": digest(target),
        "threshold": 0.78,
    }
    rebuild(source, {"b": 0.9}, meta, target)
    with pytest.raises(ValueError, match="checksum"):
        rebuild(source, {"a": 0.95}, meta, target)
    assert digest(target) == meta["jsonl_sha256"]
