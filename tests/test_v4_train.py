"""Offline checks of v4 cache alignment, matched student inputs and resumability."""

import json
import sys

import numpy as np
import pytest

from experiments import v4_train as sweep


def task(i):
    return {
        "task_id": f"rule-{i}",
        "domain": "pilot",
        "descriptions": [f"Find concept {i}"],
        "positives": [f"Yes {i}"],
        "hard_negatives": [f"No {i}"],
    }


def test_nested_prefixes_and_split():
    rows = [task(i) for i in range(200)]
    rows[20]["positives"] = ["YES 21!"]
    v3 = [task(44)]
    train, dev = sweep.split_v4(rows, v3)
    assert len(dev) == 6
    assert all(t["family_id"] == t["task_id"] for t in dev)
    assert set(train) >= {20, 21, 44}
    np.testing.assert_array_equal(train, sorted(train))
    assert {rows[i]["task_id"] for i in train}.isdisjoint(t["task_id"] for t in dev)
    assert sweep.split_v4(rows, v3)[1] == dev
    assert len(sweep.split_v4([task(i) for i in range(20000)], [])[1]) == 512


def test_ratio_and_size_plans():
    plans = sweep.plans(10243)
    assert plans["v4_mix000"] == (0, 0)
    assert plans["v4_mix100"] == (100, 10243)
    assert plans["v4_mix025"] == (25, 10243)
    assert plans["v4_size10000"] == (100, 10000)
    assert "v4_size20000" not in plans
    assert len(plans) == 9


def test_offsets_skip_dev_rows():
    ids, counts = sweep.join_indices(
        np.array([[1, 0, 2]]),
        np.array([[1, 2]]),
        3,
        np.array([[1, 1], [2, 2], [2, 1], [1, 3]]),
        np.array([1, 3]),
    )
    np.testing.assert_array_equal(ids, [[1, 0, 2, 0], [5, 6, 7, 8], [12, 13, 14, 15]])
    np.testing.assert_array_equal(counts, [[1, 2], [2, 2], [1, 3]])


def tiny_gate(tasks):
    sweep.CK.mkdir()
    sweep.V4.parent.mkdir()
    sweep.V4.write_text("".join(json.dumps(r) + "\n" for r in tasks))
    vectors = sweep.CK / "v4_vectors.npy"
    n = sum(len(t["positives"]) + len(t["hard_negatives"]) for t in tasks)
    np.save(vectors, np.eye(n, sweep.DIM, dtype=np.float32))
    vectors.with_suffix(".json").write_text(
        json.dumps(
            {
                "jsonl_sha256": sweep.digest(sweep.V4),
                "vectors_sha256": sweep.digest(vectors),
                "n_tasks": len(tasks),
                "n_passages": n,
                "model": sweep.BASE,
                "prefix": "passage: ",
                "dim": sweep.DIM,
                "dtype": "float32",
            }
        )
    )


def test_reject_reordered_snapshot(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tiny_gate([task(0), task(1)])
    sweep.load_v4()
    sweep.V4.write_text("".join(json.dumps(task(i)) + "\n" for i in (1, 0)))
    with pytest.raises(ValueError, match="digest mismatch"):
        sweep.load_v4()


def test_sweep_cpu_smoke(tmp_path, monkeypatch):
    """Exercise the actual CLI, GPU table transfer redirected to CPU, stubbed model calls."""
    import torch

    from experiments import v3_train

    monkeypatch.chdir(tmp_path)
    tiny_gate([task(i) for i in range(20)])
    sweep.POOL.write_text("tiny pool")
    (sweep.CK / "v2.pt").write_bytes(b"tiny v2")
    v3 = [task(i) for i in range(40, 48)]
    monkeypatch.setattr(v3_train, "synthetic_splits", lambda path, seed: (v3, []))
    monkeypatch.setattr(
        v3_train, "embed", lambda texts: np.eye(len(texts), sweep.DIM, dtype=np.float32)
    )
    allocate = torch.empty
    monkeypatch.setattr(
        torch, "empty", lambda size, dtype, device: allocate(size, dtype=dtype)
    )
    ran = {}

    def mock_run(name, data, seed, steps, mix):
        tasks, n, ids, counts, vectors, targets = data
        assert n == 8 and len(tasks) == len(counts) == len(ids)
        assert seed == 42 and steps == 800 and targets is None
        for i in range(n, len(tasks)):
            original_index = int(tasks[i]["descriptions"][0].split()[-1])
            assert vectors[ids[i, 0]].argmax().item() == 2 * original_index
            assert vectors[ids[i, 1]].argmax().item() == 2 * original_index + 1
        ran[name] = (mix, len(tasks) - n)
        (sweep.CK / f"{name}.safetensors").write_bytes(b"stub")

    monkeypatch.setattr(v3_train, "run", mock_run)
    argv = ["v4_train", "--ratios", "0", "25", "100", "--sizes", "5", "100"]
    monkeypatch.setattr(sys, "argv", argv)
    sweep.main()
    assert ran == {
        "v4_mix000": (0, 0),
        "v4_mix025": (0.25, 19),
        "v4_mix100": (1, 19),
        "v4_size5": (1, 5),
    }
    assert len(sweep.DEV.read_text().splitlines()) == 1
    ran.clear()
    sweep.main()
    assert not ran
    monkeypatch.setattr(sys, "argv", [*argv, "--steps", "2"])
    with pytest.raises(ValueError, match="does not match"):
        sweep.main()


def test_scope_controls_are_training_positions():
    tasks = [{"scope": "genre-specific" if i % 2 else "cross-genre"} for i in range(9)]
    train = np.array([0, 2, 3, 5, 6, 7])
    controls = sweep.scope_controls(tasks, train, 2)
    assert train[controls["v4_specific"]].tolist() == [3, 5]
    assert train[controls["v4_general"]].tolist() == [0, 2]
    with pytest.raises(ValueError, match="Need 4"):
        sweep.scope_controls(tasks, train, 4)


def test_passage_matching_preserves_classes_and_balances_lengths():
    from experiments.v4_matched import match
    from experiments.v4_shortcuts import shortcuts

    row = {
        "descriptions": ["test"],
        "positives": ["one", "two", "three four", "a b c d"],
        "hard_negatives": ["five six", "seven", "eight nine", "e f g"],
    }
    order = match(row, np.random.default_rng(42))
    assert len(order) == len(set(order)) == 4
    assert max(order[:2]) < 4 <= min(order[2:])
    row["positives"] = [row["positives"][i] for i in order[:2]]
    row["hard_negatives"] = [row["hard_negatives"][i - 4] for i in order[2:]]
    assert shortcuts(row)[2] == 0.5
    assert (
        match(
            {"positives": ["a"], "hard_negatives": ["b c"]}, np.random.default_rng(42)
        )
        == []
    )
