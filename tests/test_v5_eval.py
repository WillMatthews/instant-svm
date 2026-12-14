"""Offline tests for v5 model and calibration selection."""

import json

import numpy as np
import pytest

from experiments import v5_eval


def data(n=20):
    b = np.resize([-0.8, 0.8, 0.75, -0.75], n)
    return {
        "scores": np.array([0.4, -0.4, -2.0, np.nan]) + b[:, None],
        "labels": np.tile([1, 0, 2, -1], (n, 1)),
        "weights": np.ones((n, 3)),
        "background": np.linspace(-1.0, 1.0, 16) + b[:, None],
        "bias": b,
        "groups": np.arange(n) // 2,
    }


def test_replacement_discards_raw_bias_and_test_outcomes():
    cal, test = data(), data(4)
    selection, raw, _ = v5_eval.fit_thresholds(cal, test)
    assert selection["folds"] == 5 and selection["families"] == 10
    assert selection["oof"]["replace"]["f1"] == 1
    assert selection["oof"]["unshifted"]["f1"] < 1
    # Changing both observed margins and biases by the same constant must
    # cancel under full replacement, including the optional global F1 offset.
    for d in (cal, test):
        for k in ("scores", "background", "bias"):
            d[k] += 5
    test.pop("scores")
    test.pop("labels")
    _, shifted, _ = v5_eval.fit_thresholds(cal, test)
    for name in ("replace", "replace_f1"):
        np.testing.assert_allclose(raw[name], shifted[name] + 5, atol=1e-7)


def test_group_predictions_do_not_fit_their_own_labels():
    cal = data()
    # All inputs are identical apart from a large label-dependent shift in family zero.
    # Recover per-row predictions by selecting the same variant in both runs.
    before, _, oof = v5_eval.fit_thresholds(cal, cal)
    changed = data()
    changed["scores"][:2] += 0.01
    after, _, altered = v5_eval.fit_thresholds(changed, cal)
    assert before["selected"] == after["selected"] != "unshifted"
    np.testing.assert_allclose(oof[:2], altered[:2])


def test_balanced_selection_and_matched_pairs():
    suites = {
        k: [
            {"family_id": f"{k}-{i // 2}", "descriptions": ["sample"]} for i in range(n)
        ]
        for k, n in (("dev3", 20), ("dev", 4), ("cal", 20), ("ood5", 4))
    }
    models = [
        "v5_mix0800",
        "v5_rank0800",
        "v5_v3v40800",
        "v5_mix1600",
        "v5_rank1600",
        "v5_v3v41600",
    ]
    current = None
    calls = []

    def load(name):
        nonlocal current
        current = name

    def score(k):
        calls.append(k)
        n = len(suites[k])
        d = data(n)
        if k in ("dev3", "dev") and current.startswith(("v5_mix", "v5_rank")):
            # Mix gets AUC 1 on the larger set and 0 on the other. Rank gets
            # 0.75 on both. The reference models are perfect but ineligible.
            if current.startswith("v5_rank"):
                d["scores"][: n // 4] *= -1
            elif k == "dev":
                d["scores"] *= -1
        return d

    report = v5_eval.evaluate(suites, models, load, score)
    assert calls[:14] == ["dev3", "dev"] * 7
    assert calls.count("cal") == 7
    assert report["selected"] == "v5_rank0800"
    assert report["dev"]["v5_mix0800"]["auc"] == 0.5
    assert report["dev"]["v5_v3v40800"]["auc"] == 1
    for pair in ("v5_rank1600-v5_mix1600", "v5_mix1600-v5_v3v41600", "v5_rank0800-v2"):
        interval = report["paired"][pair]["ood5"]
        assert set(interval) == {"auc", "f1", "adjusted_f1"}
        assert interval["auc"]["groups"] == 2
    for name in ["v2", *models]:
        raw = report["tests"][name]["ood5"]
        adj = report["adjusted"][name]["ood5"]
        assert raw["auc"] == adj["auc"]
        assert 0 <= adj["brier"] <= 1
        assert adj["f1"] > raw["f1"]
    json.dumps(report, allow_nan=False)


def test_saved_cache_has_only_safe_arrays(tmp_path):
    cal = data()
    cal["groups"] = cal["groups"].astype(object)
    path = tmp_path / "cache.npz"
    v5_eval.save_calibration(path, cal, np.ones((16, 3)))
    with np.load(path, allow_pickle=False) as f:
        for k in (
            "scores",
            "labels",
            "weights",
            "background",
            "groups",
            "bias",
            "background_vectors",
        ):
            assert not f[k].dtype.hasobject
        np.testing.assert_equal(f["scores"], cal["scores"])
    cal["bias"] = cal["bias"].astype(object)
    with pytest.raises(ValueError, match="object"):
        v5_eval.save_calibration(path, cal, np.ones((16, 3)))
