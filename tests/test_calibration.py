"""Offline checks for the calibration sweep and the warm embedding cache."""

from unittest.mock import Mock, patch

import numpy as np
import pytest

from instant_svm.bench import HypernetScorer, _task
from instant_svm.calibration import experiment, fit_bias_shift, shift_bias
from instant_svm.model import GeneratedSVM


def test_exact_macro_f1_sweep_matches_exhaustive_search():
    rng = np.random.default_rng(0)
    for _ in range(25):
        scores = [rng.integers(-5, 6, size=n) for n in (5, 10, 50)]
        labels = [np.r_[1, 0, rng.integers(2, size=len(s)-2)] for s in scores]

        def macro_f1(shift):
            return np.mean([2 * y[s + shift > 0].sum() / (y.sum() + (s + shift > 0).sum())
                            for s, y in zip(scores, labels)])

        shift = fit_bias_shift(scores, labels)
        assert macro_f1(shift) == max(map(macro_f1, range(-6, 7)))
    assert fit_bias_shift([np.array([-1, 3])], [np.array([0, 1])]) == 0
    assert fit_bias_shift([np.array([-4, -2])], [np.array([0, 1])]) == 3
    with pytest.raises(ValueError):
        fit_bias_shift([np.array([np.nan, 2])], [np.array([1, 0])])


def test_shift_bias_preserves_order_and_does_not_mutate_svm():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(8, 3))
    for w, b in ((rng.normal(size=3), 0.1), (rng.normal(size=(2, 3)), [1.0, -1.0])):
        svm = GeneratedSVM(w, b, "example")
        scores = svm.score(x)
        adjusted = shift_bias(svm, 0.25)
        np.testing.assert_allclose(adjusted.score(x), scores + 0.25)
        np.testing.assert_array_equal(adjusted.score(x).argsort(), scores.argsort())
        np.testing.assert_array_equal(svm.score(x), scores)


def test_development_only_shift_and_overlap_guard():
    dev = [_task("dev", "rule one", {}, ["x"], ["y"])]
    test = [_task("test", "rule two", {}, ["a"], ["b"])]
    scorer = Mock()
    scorer.score.side_effect = [[np.array([-2, -4])], [np.array([-1, -7])]]
    report = experiment(scorer, dev, {"test": test})
    metrics = report["test"]["test"]
    assert report["bias_shift"] == 3
    assert metrics["baseline"]["f1"] == 0 and metrics["adjusted"]["f1"] == 1
    assert metrics["baseline"]["auc"] == metrics["adjusted"]["auc"]
    with pytest.raises(ValueError, match="overlap"):
        experiment(scorer, dev, {"test": dev})


def test_benchmark_stacks_once_per_task_and_batches_unique_passages():
    scorer = HypernetScorer.__new__(HypernetScorer)
    scorer.cfg = {"text_prefix": "passage: "}
    scorer._cache = {}
    scorer.embedder = Mock()
    scorer.embedder.encode.return_value = np.array([[1], [2], [3]])
    scorer.generate = lambda descs: [GeneratedSVM(np.array([float(d)]), 0, d) for d in descs]
    a, b = ["a", "b"], ["b", "c", "b"]
    items = [("1", a), ("2", a), ("3", b)]
    with patch("instant_svm.bench.np.stack", wraps=np.stack) as stack:
        scores = scorer.score(items)
        assert stack.call_count == 2
    assert [s.tolist() for s in scores] == [[1, 2], [2, 4], [6, 9, 6]]
    scorer.score(items)
    assert scorer.embedder.encode.call_count == 1
    assert scorer.embedder.encode.call_args.args[0] == ["passage: a", "passage: b", "passage: c"]
