"""Local-only checks for expansion scheduling, budget accounting and publication gates."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest

from experiments.package_genres import validate
from instant_svm import generate_families as gen
from instant_svm.audit_families import verified
from instant_svm.expand_genres import BASE, JOBS, REGULAR, run
from instant_svm.genres import CONTEXTS, EXTRA_GROUPS, GROUPS


def test_schedule():
    names = {
        g for categories in (GROUPS, EXTRA_GROUPS) for group in categories.values() for g in group.split("|")
    }
    assert len(names) == 260
    assert not names.intersection(gen.GENRES)
    assert len(set(JOBS)) == len(JOBS)
    assert len(REGULAR) == len(names) * len(CONTEXTS)
    for start, n in ((0, 200), (len(BASE), 60)):
        for j in range(len(CONTEXTS)):
            cycle = JOBS[start + j * n : start + (j + 1) * n]
            assert len({g for g, _ in cycle}) == n


def test_cross_model_budget(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    gen.setup(tmp_path)
    with patch("urllib.request.urlopen") as send:
        reply = send.return_value.__enter__.return_value
        reply.read.return_value = json.dumps(
            {
                "usage": {"prompt_tokens": 7, "completion_tokens": 13},
                "choices": [{"message": {"content": "{}"}}],
            }
        ).encode()
        for model in ("gpt-5.4-mini", "gpt-5.6-luna", gen.MODEL):
            gen.request(model, "hello", 30, 1, root=tmp_path, model=model)
        with sqlite3.connect(tmp_path / "usage.sqlite") as db:
            assert dict(db.execute("select id,cost from calls")) == {
                "gpt-5.4-mini": 638,
                "gpt-5.6-luna": 170,
                gen.MODEL: 72,
            }
        with pytest.raises(ValueError, match="Maximum"):
            run(1, 1, 10.01)
        assert send.call_count == 3


def test_parallel_reservations(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    gen.setup(tmp_path)

    def reserve(i):
        try:
            gen.request(f"run{i}", "a", 100, 0.00025, root=tmp_path)
        except RuntimeError as exc:
            assert "budget" in str(exc)
        except TimeoutError:
            pass

    with patch("urllib.request.urlopen", side_effect=TimeoutError) as send, ThreadPoolExecutor(8) as pool:
        list(pool.map(reserve, range(15)))
    assert send.call_count == 2


def test_publication_gate(tmp_path):
    cells = [[f"Example {i} version {j}" for j in range(6)] for i in range(4)]
    rules = {k: [f"Select {k}", f"Find {k}"] for k in gen.RULES}
    family = list(gen.rows(1, "labels", "trial", rules, cells))
    assert len(validate(family)) == 24
    family[0]["descriptions"][1] = "test property A"
    with pytest.raises(ValueError, match="ambiguous"):
        validate(family)
    family[0]["descriptions"][1] = "Find first"
    family[2]["positives"] = family[0]["positives"]
    with pytest.raises(ValueError, match="truth table"):
        validate(family)
    raw = dict(
        zip(("neither", "a_only", "b_only", "both"), cells),
        rules={k: [f"{k}: description {i}" for i in range(4)] for k in gen.RULES},
    )
    (tmp_path / "gen1.json").write_text(json.dumps(raw))
    (tmp_path / "audit1.json").write_text(json.dumps({"genre_ok": False}))
    with pytest.raises(ValueError, match="genre mismatch"):
        verified(1, "labels", "trial", root=tmp_path, check_genre=True)


@pytest.mark.parametrize(
    ("genre", "valid", "invalid"),
    [
        ("CSV rows with column headers", "who,where\nAri,London", "who,where\nAri"),
        ("YAML configuration snippets", "name: Moss\nversion: 2", "a note on the change"),
        ("JSON event records", '{"type":"arrival"}', '{"type":"arrival"'),
    ],
)
def test_structured_checks(genre, valid, invalid):
    from experiments.package_genres import well_formed

    assert well_formed(genre, valid)
    assert not well_formed(genre, invalid)
