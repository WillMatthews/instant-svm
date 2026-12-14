"""Synthetic tests for post-training intercept estimation with independent tasks."""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from experiments.v3_calibrate import choose, evaluate, load, metrics


def make_data(start=0):
    drift = np.tile([-1.0, 1.0, -0.8, 0.8], 20)
    scores = drift[:, None] + np.array([0.45, 0.35, -0.25, -0.55, -2, np.nan])
    labels = np.tile([1, 1, 0, 0, 2, -1], (len(drift), 1))
    return {
        "scores": scores,
        "labels": labels,
        "bias": drift,
        "weights": np.column_stack((drift, np.ones(len(drift)))),
        "background": drift[:, None] + np.linspace(-1.0, 1.0, 256),
        "groups": start + np.arange(len(drift)) // 4,
    }


def test_inductive_and_rank_preserving():
    train, test = make_data(), make_data(100)
    report = evaluate(train, test)
    rows = report["test"]
    assert rows["learned"]["f1"] == 1 and rows["unshifted"]["f1"] < 0.8
    assert report["development"]["grouped"]
    for s, y, shift in zip(test["scores"], test["labels"], report["learned_shifts"]):
        mask = y >= 0
        assert roc_auc_score(y[mask] == 1, s[mask] + shift) == rows["unshifted"]["auc"]
    test["scores"] += 10.0
    test["labels"][:, [0, 2]] = test["labels"][:, [2, 0]]
    assert evaluate(train, test)["learned_shifts"] == report["learned_shifts"]


def test_padding_and_guardrails(tmp_path):
    path = tmp_path / "data.npz"
    data = make_data()
    data["scores"] = np.tile([-1, -2, -0.1, -0.1, -3, np.nan], (80, 1))
    np.savez(path, **data)
    dev = load(path)
    # Predicting every positive and hard negative improves F1 at a forbidden cost.
    assert metrics(dev, 2.5)["f1"] > metrics(dev, 0.0)["f1"]
    assert choose(dev, np.full(80, 2.5))[0] == 0.0
    assert metrics(dev, 2.5)["precision"] == 0.5
    assert metrics(dev, 2.5)["hn_acc"] == 0.0
    with pytest.raises(ValueError, match="overlap"):
        evaluate(dev, dev)
    data["scores"][0, -1] = 0.0
    np.savez(path, **data)
    with pytest.raises(ValueError, match="padding"):
        load(path)


def test_probability_map_is_monotone_and_equally_weights_tasks():
    from instant_svm.probabilities import ProbabilityMap

    x = np.array([[0.1, -0.1, np.nan], [0.2, -0.2, np.nan]])
    y = np.array([[1, 0, -1], [1, 0, -1]])
    model = ProbabilityMap.fit(x, y)
    assert np.all(np.diff(model.predict(np.arange(-2, 3) * 0.01)) > 0)
    assert model.metrics(x, y)["brier"] < ProbabilityMap().metrics(x, y)["brier"]
    assert model.metrics(x, y) == model.metrics(x[:, :2], y[:, :2])
    assert ProbabilityMap().metrics([[0, 0, 0], [0, 0, 0]], [[1, -1, -1], [0, 0, 0]])[
        "ece10"
    ] == pytest.approx(0.0)
    with pytest.raises(ValueError):
        ProbabilityMap(-0.5)
