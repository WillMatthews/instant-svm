"""CPU-only checks for the GPU sweep's splits, selection, and reporting."""

import json

import numpy as np
import pytest

from experiments import v4_eval


def _suites():
    return {
        name: [
            {
                "family_id": f"{name}-{i // 2}",
                "descriptions": ["canonical", "alternate"],
            }
            for i in range(n)
        ]
        for name, n in (("dev", 4), ("cal", 12), ("real", 8), ("genre_test", 4))
    }


def test_select_before_tests_and_keep_calibration_separate():
    suites = _suites()
    calls = []
    current = None

    def load(name):
        nonlocal current
        current = name

    def score(suite, i=0):
        calls.append((current, suite, i))
        n = len(suites[suite])
        source = np.tile([0.6, -0.3, -0.6, np.nan], (n, 1))
        if (suite == "dev") == (current == "v4_mix000"):
            source *= -1.0
        return {
            "scores": source,
            "labels": np.tile([1, 0, 2, -1], (n, 1)),
            "groups": np.array([r["family_id"] for r in suites[suite]]),
            "weights": np.ones((n, 3)),
            "bias": np.zeros(n),
            "background": np.zeros((n, 5)),
        }

    names = [
        "v4_mix000",
        "v4_legacy",
        "v4_specific",
        "v4_general",
        "v4_matched",
        "v4_mix025",
    ]
    report = v4_eval.evaluate(suites, names, load, score)
    assert calls[: len(names) + 1] == [(name, "dev", 0) for name in ["v2", *names]]
    assert [c for c in calls if c[1] == "cal"] == [("v4_mix025", "cal", 0)]
    assert report["selected"] == "v4_mix025"
    # The development winner deliberately fails on the test set.
    assert report["tests"]["v4_mix025"]["real"]["auc"] == 0.0
    assert report["tests"]["v4_mix000"]["real"]["auc"] == 1.0
    pair = report["paired"]["v4_mix025-v4_mix000"]["real"]
    assert pair["auc"]["groups"] == 4 and pair["f1"]["delta"] == -1.0
    assert report["phrasing"]["v2"]["real"][0]["auc"] == 0.0
    assert "genre_test" not in report["phrasing"]["v2"]
    cal = report["calibration"]
    assert cal["threshold_selection"]["grouped"]
    assert cal["platt"]["slope"] > 0
    for key in ("real", "genre_test"):
        assert set(cal["probabilities"][key]) == {"sigmoid", "platt"}
        assert (
            cal["thresholds"][key]["unshifted"]["f1"]
            == report["tests"]["v4_mix025"][key]["f1"]
        )
    json.dumps(report, allow_nan=False)


def test_rejects_overlapping_calibration_groups():
    suites = _suites()
    suites["cal"][0]["family_id"] = suites["real"][1]["family_id"]
    with pytest.raises(ValueError, match="Overlapping cal and real"):
        v4_eval.validate(suites)


def test_load_suites_with_heldout_and_padding(monkeypatch):
    task = {
        "descriptions": ["sample"],
        "positives": ["a"],
        "hard_negatives": ["b"],
        "easy_negatives": ["c"],
        "family_id": "sample",
    }
    monkeypatch.setattr(v4_eval, "rows", lambda _: [task])
    read = v4_eval.read
    monkeypatch.setattr(
        v4_eval,
        "read",
        lambda name: (
            [{"family_id": "cal", "descriptions": ["a"]}] * 2048
            if name == "cal"
            else read(name)
        ),
    )
    suites = v4_eval.load_tasks(heldout=True, skip_genre=True)
    assert suites["dev"][0]["labels"] == [1, 0, 2]
    assert suites["dev"][0]["texts"] == ["a", "b", "c"]
    counts = v4_eval.validate(suites)
    assert counts["heldout"]["tasks"] == 200
    assert counts["heldout"]["descriptions"] == 9
    assert counts["real"]["families"] == 10
    assert counts["informal"]["families"] == 6
    assert counts["challenge"]["tasks"] == 60
    assert "genre_test" not in suites


def test_checkpoint_split_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr(v4_eval, "CK", tmp_path)
    dev = tmp_path / "dev.jsonl"
    dev.write_text("dev")
    digest = v4_eval.provenance(["model"], dev)["dev_sha256"]
    (tmp_path / "model.json").write_text(json.dumps({"dev": digest}))
    assert v4_eval.provenance(["model"], dev)["training"]["model"]["dev"] == digest
    dev.write_text("different")
    with pytest.raises(ValueError, match="split mismatch"):
        v4_eval.provenance(["model"], dev)
