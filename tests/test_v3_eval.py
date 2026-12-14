"""Offline tests for matched scoring, label alignment and distillation."""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from experiments.v3_diagnostics import compose, compressed
from experiments.v3_eval import auc, index, paired
from experiments.v3_train import get_teacher


def test_auc_matches_sklearn_with_padding_and_ties():
    s = np.array([[0.0, 0.1, 0.1, np.nan], [1, 2, 3, 4]])
    y = np.array([[1, 0, 1, -1], [1, 1, 2, 0]])
    ref = [roc_auc_score(b[b >= 0] == 1, a[b >= 0]) for a, b in zip(s, y, strict=True)]
    np.testing.assert_allclose(auc(s, y), ref)
    r = paired(np.array([1.0, 1.0, 0.0]), np.zeros(3), np.array(["x", "x", "y"]))
    assert r["groups"] == 2 and r["delta"] == 0.5


def test_composed_planes_follow_text_not_position():
    tasks = [
        {"family_id": "f", "texts": words.split(), "rule": rule, "labels": [1, 0]}
        for rule, words in [
            ("a", "x y"),
            ("b", "y x"),
            ("a_only", "y x"),
            ("not_b", "x y"),
        ]
    ]
    ids, y, _ = index(tasks, {})
    np.testing.assert_array_equal(ids, [[0, 1], [1, 0], [1, 0], [0, 1]])
    s = np.array([[3.0, -1], [2, -3], [0, 0], [0, 0]])
    output = {
        k: new["scores"] for k, _, new in compose(tasks, {"scores": s, "labels": y})
    }
    np.testing.assert_array_equal(output["exclusion"], [[-2, 3]])
    np.testing.assert_array_equal(output["inverse"], [[3, -2]])


def test_zero_weight_quantization():
    d = {
        "scores": np.array([[-0.25, 0.1, np.nan]]),
        "weights": np.zeros((1, 3)),
        "labels": np.array([[0, 1, -1]]),
    }
    for mode in ("fp16", "int8"):
        result = compressed(d, np.ones((2, 3)), np.array([[0, 1, 0]]), mode)
        np.testing.assert_array_equal(d["scores"], result["scores"])


def test_teacher_alignment(tmp_path, monkeypatch):
    from experiments import v3_train

    monkeypatch.setattr(v3_train, "POOL", tmp_path / "rows")
    v3_train.POOL.write_text("example")
    monkeypatch.setattr(v3_train, "CK", tmp_path)
    np.savez(
        tmp_path / "teacher.npz",
        sha256=v3_train._digest(v3_train.POOL),
        task_ids=["a", "b"],
        offsets=[0, 2, 5],
        scores=[1, 2, 3, 4, 5],
    )
    tasks = [{"task_id": "a"}, {"task_id": "b"}]
    counts = np.array([[1, 1], [1, 2]])
    np.testing.assert_array_equal(
        get_teacher(tasks, counts, 3), [[1, 2, np.nan], [3, 4, 5]]
    )
    with pytest.raises(AssertionError):
        get_teacher(tasks[::-1], counts, 3)


def test_cross_encoder_restores_pair_order():
    import torch

    from instant_svm.cross_encoder import CrossEncoderScorer

    scorer = CrossEncoderScorer.__new__(CrossEncoderScorer)
    scorer.batch, scorer.device = 2, "cpu"
    scorer.model = lambda desc, texts, device: torch.tensor([int(x) for x in texts])
    scores = scorer.score(
        [("a long prompt", ["100", "1"]), ("a", ["8", "42"]), ("b", [])]
    )
    assert [s.tolist() for s in scores] == [[100, 1], [8, 42], []]


def test_coverage_batches():
    from experiments.v3_train import BATCH, epoch_batches

    batches = epoch_batches(281, 2, np.random.default_rng(42))
    assert batches.shape == (6, BATCH)
    for epoch in batches.ravel()[:562].reshape(2, 281):
        np.testing.assert_array_equal(np.sort(epoch), np.arange(281))


def test_bench_v3_standalone():
    from instant_svm.bench import evaluate, load_ood_v3

    suites = load_ood_v3()
    assert {k: len(s) for k, s in suites.items()} == {
        "challenge": 60,
        "commons": 80,
        "prompts": 24,
    }

    class Constant:
        def score(self, items):
            return [np.zeros(len(texts)) for _, texts in items]

    r = evaluate(Constant(), suites["commons"][:2])
    assert r["_rephrased"]["auc"] == 0.5
    assert r["canonical"]["hn_acc"] == 1.0
    assert r["_per_task_canonical"][0]["family_id"] == suites["commons"][0]["family_id"]
