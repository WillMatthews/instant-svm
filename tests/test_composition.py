"""Offline tests for same-text training and family-safe validation."""

import random

import numpy as np
import torch

from instant_svm.composition import consistency_loss, split_indices, training_records
from instant_svm.datasets_builder import MultiTaskBundle, PreEmbeddedTask
from instant_svm.model import batch_logits, compute_hypernet_loss
from instant_svm.train import BalancedTaskSampler, _validation_examples, sample_training_batch


def _sampler():
    tasks = []
    for i, (label, pos) in enumerate((("A", [0, 1]), ("B", [1, 2]), ("not A", [2, 3]), ("not B", [0, 3]))):
        title = "Detect when a text matches " + label
        tasks.append(PreEmbeddedTask(
            str(i), "synthetic", "topic", title, [title, f"Does this match {label}?"],
            np.array(pos), np.setdiff1d(np.arange(4), pos), np.ones(4), 0, "family"
        ))
    return BalancedTaskSampler(MultiTaskBundle("fake", "", np.eye(4, dtype=np.float32),
                                               tasks, [], np.arange(4), np.arange(4)))


def _sample(**kwargs):
    pairs, rows = [], []
    descs, x, y, w = sample_training_batch(
        _sampler(), 8, 2, 1, 1, "query: ", kwargs.pop("disjunction_prob", 0), kwargs.pop("negation_prob", 0),
        np.random.default_rng(11), random.Random(11), pairs=pairs, teacher_rows=rows, **kwargs
    )
    return descs, x, y, w, pairs, rows


def test_split_by_family():
    ids = ["a", "b", "a", "b", None]
    train, val = split_indices(ids, 42, .5)
    assert sorted(train + val) == list(range(len(ids)))
    assert {ids[i] for i in train}.isdisjoint({ids[i] for i in val})
    rows = [{"family_id": "one", "heldout_phrasing_eval": True}, {"family_id": "one"}, {"idea": "other"}]
    assert training_records(rows) == rows[-1:]
    order = list(range(40))
    random.Random(42).shuffle(order)
    assert split_indices([None] * 40, 42, .1) == (order[4:], order[:4])


def test_shared_text_rows_keep_exact_labels():
    _, x, y, _, pairs, rows = _sample(family_prob=1)
    assert not pairs
    assert x[::2].equal(x[1::2])
    for i, (task, ids) in enumerate(rows):
        np.testing.assert_array_equal(x[i].argmax(1), ids)
        np.testing.assert_array_equal(y[i], np.isin(ids, task.pos_indices))
        assert y[i].unique().numel() == 2
    assert all((y[i] != y[i + 1]).any() for i in range(0, len(rows), 2))
    for pos, hard, easy in _validation_examples(_sampler().bundle.train_tasks, np.arange(100)):
        assert len(pos) == len(hard) == 2 and len(easy) == 0


def test_consistency_sampling_and_loss():
    for sign, options in ((1, {"paraphrase_weight": .1}), (-1, {"complement_weight": .1})):
        descs, x, y, w, pairs, rows = _sample(**options)
        assert pairs == [(i, sign) for i in range(0, 8, 2)]
        for i, _ in pairs:
            assert descs[i] != descs[i + 1]
            assert x[i].equal(x[i + 1])
            assert y[i].equal(y[i + 1] if sign == 1 else 1 - y[i + 1])
            assert w[i].equal(sign * w[i + 1])
            task, ids = rows[i + 1]
            np.testing.assert_array_equal(y[i + 1], np.isin(ids, task.pos_indices))
        scores = (2 * y - 1).requires_grad_()
        assert consistency_loss(scores, pairs, 1, 1).item() == 0
        shuffled = scores.clone()
        shuffled[0] *= -1
        error = consistency_loss(shuffled, pairs, 1, 1)
        assert error.item() == 1
        error.backward()
        assert scores.grad.abs().sum() > 0


def test_composition_ablation():
    for flag in ("negation_prob", "disjunction_prob"):
        legacy, *_ = _sample(**{flag: 1}, augmentation="legacy")
        repaired, _, _, _, _, rows = _sample(**{flag: 1})
        assert all("about Detect" in d or "to Detect" in d or "involve Detect" in d or "involving Detect" in d
                   for d in legacy)
        assert all("about Detect" not in d for d in repaired)
        assert any(t is None for t, _ in rows)
        assert all(t is not None for t, _ in _sample(**{flag: 1}, augmentation="none")[-1])


def test_reused_logits_match_standard_loss():
    _, x, y, _, _, _ = _sample()
    for dims in [(8, 4), (8, 3, 4)]:
        w = torch.randn(dims, requires_grad=True)
        b = torch.randn(dims[:-1])
        direct, _ = compute_hypernet_loss(w, b, x, y)
        shared, metrics = compute_hypernet_loss(w, b, x, y, logits=batch_logits(w, b, x), collect_metrics=False)
        assert metrics == {}
        assert direct.equal(shared)
        shared.backward()
        assert torch.isfinite(w.grad).all()


def test_family_diagnostics_distinguish_agreement_and_correctness():
    from instant_svm.eval_families import evaluate_families

    texts = ["a", "b", "ab", "none"]
    labels = {"A": {"a", "ab"}, "not A": {"b", "none"}, "B": {"b", "ab"}}
    rows = [{"family_id": "f", "descriptions": [k, k + "!"], "positives": list(v),
             "hard_negatives": [t for t in texts if t not in v]} for k, v in labels.items()]

    class Exact:
        def score(self, items):
            return [np.array([1 if t in labels[d.rstrip("!")] else -1 for t in xs]) for d, xs in items]

    class Constant:
        def score(self, items):
            return [np.ones(len(xs)) for _, xs in items]

    hit = evaluate_families(Exact(), rows)
    assert hit["changed_both_correct"] == hit["unchanged_both_correct"] == 1
    assert hit["complement_both_correct"] == hit["paraphrase_f1"] == 1
    miss = evaluate_families(Constant(), rows)
    assert miss["paraphrase_agreement"] == 1
    assert miss["complement_flip_rate"] == miss["changed_both_correct"] == 0


def test_compiled_complement():
    import pytest
    from instant_svm.model import GeneratedSVM

    svm = GeneratedSVM(np.array([1., 2.]), -1., "a", "mock")
    x = np.array([[0., 1.], [0., 0.], [1., 0.]])
    inverse = svm.complement()
    np.testing.assert_array_equal(inverse.score(x), -svm.score(x))
    assert inverse.predict(x).tolist() == [-1, 1, 1]
    with pytest.raises(ValueError, match="soft OR"):
        GeneratedSVM(np.ones((2, 2)), np.zeros(2), "a").complement()
