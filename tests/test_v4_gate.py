"""Offline parity, cache invalidation and snapshot tests for the v4 gate."""

import hashlib
import json

import numpy as np
import pytest
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

from experiments import v4_gate as gate


class FakeE5:
    def __init__(self):
        self.calls = []

    def encode(self, texts, batch_size, normalize_embeddings, show_progress_bar):
        assert normalize_embeddings
        self.calls.append(texts)
        x = np.zeros((len(texts), gate.DIM), dtype=np.float32)
        for i, text in enumerate(texts):
            assert text.startswith("passage: ")
            _, task, label, idx = text.split()
            x[i, 0] = 1 if (task == "bad" or label == "+") else -1
            if task != "bad":
                x[i, int(idx) + 1] = 0.01
        return x / np.linalg.norm(x, axis=1, keepdims=True)


def task(name):
    return {
        "task_id": name,
        "descriptions": ["héllo"],
        "axis": "X",
        "domain": "Y",
        "topic": "t",
        "positives": [f"{name} + {i}" for i in range(6)],
        "hard_negatives": [f"{name} - {i}" for i in range(6)],
    }


def write(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def test_gate_v2_score_parity():
    rng = np.random.default_rng(111)
    x = rng.standard_normal((37, 768)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.array([1] * 16 + [0] * 21)
    preds = np.zeros_like(y)
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=42).split(x, y):
        clf = LinearSVC(
            C=1.0, class_weight="balanced", dual="auto", max_iter=3000, random_state=42
        )
        preds[va] = clf.fit(x[tr], y[tr]).predict(x[va])
    assert gate.score_task((x, 16)) == f1_score(y, preds, zero_division=0)


def test_gate_streamed_snapshots(tmp_path, monkeypatch):
    args = gate.parse_args(
        [
            "--input",
            str(tmp_path / "raw.jsonl"),
            "--output",
            str(tmp_path / "v4.jsonl"),
            "--vectors",
            str(tmp_path / "v4_vectors.npy"),
            "--cache",
            str(tmp_path / "gate.sqlite"),
            "--follow",
            "--done",
            str(tmp_path / "done"),
            "--workers",
            "2",
            "--chunk-size",
            "1",
        ]
    )
    first, more = task("X"), task("Y")
    write(args.input, [first, task("bad")])
    encoder = FakeE5()

    def deliver_final(_):
        assert not args.output.exists()
        write(args.input, [more, task("bad"), first])
        args.done.touch()

    monkeypatch.setattr(gate.time, "sleep", deliver_final)
    gate.run(args, encoder)
    assert len(encoder.calls) == 3
    assert [json.loads(line) for line in args.output.read_text().splitlines()] == [
        dict(r, cv_f1=1.0) for r in (more, first)
    ]
    matrix = np.load(args.vectors)
    assert matrix.dtype == np.float32 and matrix.shape == (24, 768)
    expected = [
        f"passage: {s}"
        for row in (more, first)
        for s in row["positives"] + row["hard_negatives"]
    ]
    np.testing.assert_array_equal(matrix, FakeE5().encode(expected, 1, True, False))
    details = json.loads(args.vectors.with_suffix(".json").read_text())
    assert (
        details["n_eligible"] == 3
        and details["n_tasks"] == 2
        and details["n_passages"] == 24
    )
    assert (
        details["jsonl_sha256"] == hashlib.sha256(args.output.read_bytes()).hexdigest()
    )
    assert (
        details["vectors_sha256"]
        == hashlib.sha256(args.vectors.read_bytes()).hexdigest()
    )
    # Reordering texts within a task must invalidate its cached passage matrix.
    first["positives"].reverse()
    more["topic"] = "Updated"
    write(args.input, [first, more])
    gate.run(args, encoder)
    assert len(encoder.calls) == 4 and encoder.calls[-1][0] == "passage: X + 5"
    np.testing.assert_array_equal(np.load(args.vectors)[0], matrix[17])
    assert json.loads(args.output.read_text().splitlines()[-1])["topic"] == "Updated"
    write(args.input, [first, first])
    with pytest.raises(ValueError, match="Duplicate"):
        gate.read_snapshot(args.input)
