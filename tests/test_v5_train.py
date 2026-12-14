"""Offline split, task indexing and sweep tests for v5 training."""

import json
import random
import sys

import numpy as np
import pytest

from experiments import v5_train as train


def task(key):
    return {
        "task_id": key,
        "descriptions": [f"rule {key}"],
        "positives": [f"positive {key}"],
        "hard_negatives": [f"negative {key}"],
    }


def test_original_holdout_and_independent_calibration():
    legacy = [task(f"old{i}") for i in range(8900)]
    train2, val2 = train.legacy_split(legacy)
    ids = list(range(8900))
    random.Random(42).shuffle(ids)
    np.testing.assert_array_equal(val2, ids[:890])
    assert not set(train2).intersection(val2)
    legacy[val2[0]]["positives"] = [legacy[train2[0]]["positives"][0].upper() + "!"]
    v4 = [task(f"new{i}") for i in range(520)]
    v3 = [task("NEW519")]
    a, b, cal2, cal4 = train.reserve(legacy, v3, v4, np.arange(1, len(v4)))
    assert len(cal2) == len(cal4) == 512
    assert set(cal2).issubset(val2) and val2[0] not in cal2
    assert not set(cal2).intersection(a)
    assert not set(cal4).intersection(b)
    assert 0 not in cal4 and 519 not in cal4
    legacy[1]["heldout_phrasing_eval"] = True
    with pytest.raises(ValueError, match="Held-out"):
        train.legacy_split(legacy)


def test_combined_cache_offsets_for_gapped_rows():
    def vec(n, start):
        values = np.zeros((n, train.DIM), np.float32)
        values[:, 0] = np.arange(start, start + n)
        return values

    pool2 = (
        np.array([[0, 1, 2, 3, 4], [5, 6, 0, 0, 0]]),
        np.array([[3, 2], [1, 1]]),
        vec(7, 0),
    )
    pool3 = (np.array([[1, 0, 2]]), np.array([[2, 1]]), vec(3, 7))
    counts4 = np.array([[1, 2], [1, 1], [2, 1], [3, 1]])
    ids, counts, vectors = train.combine(
        pool2,
        pool3,
        vec(12, 10),
        counts4,
        np.array([1]),
        np.array([1, 3]),
        device="cpu",
    )
    np.testing.assert_array_equal(counts, [[1, 1], [2, 1], [1, 1], [3, 1]])
    for row, n, expected in zip(
        ids, counts.sum(1), [[5, 6], [8, 7, 9], [13, 14], [18, 19, 20, 21]], strict=True
    ):
        np.testing.assert_array_equal(vectors[row[:n], 0], expected)


def test_cache_checks_legacy_digest(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train.CK.mkdir()
    np.savez(train.CK / "v5_legacy.npz", legacy="wrong", digest="pool")
    with pytest.raises(ValueError, match="Incompatible"):
        train.legacy_cache([], {"legacy": "legacy", "v3": "pool"}, None)


def test_immutable_splits_and_resume(tmp_path, monkeypatch):
    from experiments import v3_train

    monkeypatch.chdir(tmp_path)
    train.CK.mkdir()
    train.POOL.parent.mkdir()
    train.POOL.write_text("v3")
    train.LEGACY.write_text("v2")
    (train.CK / "v2.pt").write_bytes(b"initial")
    monkeypatch.setattr(train, "LEGACY_HASH", train.digest(train.LEGACY))
    legacy = [task(f"old{i}") for i in range(6000)]
    v3 = [task("third")]
    v4 = [task(f"v4-{i}") for i in range(1100)]
    monkeypatch.setattr(v3_train, "rows", lambda p: legacy)
    monkeypatch.setattr(v3_train, "synthetic_splits", lambda p, seed: (v3, []))
    monkeypatch.setattr(
        train,
        "load_v4",
        lambda: (v4, None, None, {"jsonl_sha256": "d", "vectors_sha256": "x"}),
    )
    monkeypatch.setattr(
        train, "split_v4", lambda tasks, old: (np.arange(512, len(tasks)), tasks[:512])
    )
    monkeypatch.setattr(train, "legacy_cache", lambda *args: None)
    monkeypatch.setattr(train, "v3_cache", lambda *args: None)
    monkeypatch.setattr(train, "combine", lambda *args: (None, None, None))
    monkeypatch.setattr(sys, "argv", ["v5_train", "--prepare-only"])
    train.main()
    files = [train.CAL, train.DEV, train.SPLIT]
    mtimes = [p.stat().st_mtime_ns for p in files]
    calids = {json.loads(s)["family_id"] for s in train.CAL.read_text().splitlines()}
    assert len(calids) == 1024
    assert {t["task_id"] for t in v4[:512]}.isdisjoint(calids)
    ran = []

    def runner(name, data, *, steps, proportions, boundaries, ranking):
        prompts, n, *_ = data
        assert len(prompts) == n == 5400 + 1 + 76
        assert steps == 800 and boundaries == (5400, 5401)
        assert prompts[5400]["descriptions"] == ["rule third"]
        assert not {r["descriptions"][0][5:] for r in prompts}.intersection(calids)
        ran.append((name, proportions, ranking))
        (train.CK / (name + ".safetensors")).write_bytes(b"student")

    monkeypatch.setattr(v3_train, "run", runner)
    for mode in ("mix", "rank", "v3v4"):
        monkeypatch.setattr(sys, "argv", ["v5_train", "--mode", mode, "--steps", "800"])
        train.main()
        train.main()
    assert ran == [
        ("v5_mix0800", (0.20, 0.55, 0.25), False),
        ("v5_rank0800", (0.20, 0.55, 0.25), True),
        ("v5_v3v40800", (0, 0.75, 0.25), False),
    ]
    assert [p.stat().st_mtime_ns for p in files] == mtimes
    info = json.loads((train.CK / "v5_rank0800.json").read_text())
    assert info["dev"] == train.digest(train.DEV) and info["cal"] == train.digest(
        train.CAL
    )
    train.CAL.write_text("different")
    with pytest.raises(ValueError, match="differs"):
        train.main()
