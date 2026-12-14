"""Offline, deterministic checks for cross-encoder targets and split integrity."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from instant_svm.bench import load_val
from instant_svm.datasets_builder import synthetic_splits
from instant_svm.distill import CrossTeacher, margin_loss, save_cache


def test_margin_loss_is_shift_invariant_and_ignores_missing_pairs():
    logits = torch.tensor([[3., 1., 0., 8.], [1., 2., 3., 4.]], requires_grad=True)
    labels = torch.tensor([[1., 0., 0., 0.], [0., 1., 1., 0.]])
    targets = torch.tensor([[4., 1., 5., torch.nan], [torch.nan] * 4])
    # Errors on the two scored pairs are (2 - 3)^2 and (3 - (-1))^2.
    assert margin_loss(logits, labels, targets).item() == 8.5
    loss = margin_loss(logits + 100., labels, targets, filtered=True)
    assert loss.item() == 1.
    loss.backward()
    assert logits.grad.tolist() == [[-2., 2., 0., 0.], [0.] * 4]
    assert margin_loss(logits, labels, -labels, filtered=True).item() == 0.


def test_cache_tracks_family_specific_text_order_and_merged_indices(tmp_path):
    texts = [str(i) for i in range(8)]
    records = []
    for family in range(4):
        for rule in range(2):
            # Reversing order and labels exposes mismatches between raw JSONL and deduplicated embedding IDs.
            xs = texts[::-1] if rule else texts
            records.append(dict(family_id=str(family), idea=f"{family}-{rule}", descriptions=[f"{family}-{rule}"],
                                positives=xs[:4], hard_negatives=xs[4:], heldout_phrasing_eval=(family == rule == 0)))
    path = tmp_path / "tasks.jsonl"
    path.write_text("\n".join(map(json.dumps, records)))
    train, val = synthetic_splits(path)
    assert len(train) == 4 and len(val) == 2
    assert {r["idea"] for r in val} == {r["name"] for r in load_val(path)}
    assert {r["family_id"] for r in train}.isdisjoint({r["family_id"] for r in val} | {"0"})
    assert all(r["family_id"] != "0" for r in val)
    scorer = SimpleNamespace(score=lambda items: [np.array(xs, dtype=float) for _, xs in items])
    output = tmp_path / "cache.npz"
    save_cache(path, train, scorer, output)
    offset = 100
    tasks = [
        SimpleNamespace(task_id=r["task_id"], source="synthetic",
                        pos_indices=np.asarray(r["positives"], int) + offset,
                        hard_neg_indices=np.asarray(r["hard_negatives"], int) + offset)
        for r in train
    ]
    bundle = SimpleNamespace(train_tasks=tasks + [SimpleNamespace(source="public")])
    teacher = CrossTeacher.from_jsonl(path, bundle, output)
    for task in tasks:
        assert teacher.by_task[task.task_id] == {offset + i: i for i in range(8)}
    scores = torch.tensor([[7., 2., 20.], [2., 1., 0.]])
    labels = torch.tensor([[1., 0., 0.], [1., 0., 0.]])
    rows = [(tasks[1], np.asarray([107, 102, 200])), (None, np.arange(3))]
    assert teacher.loss(scores, labels, rows).item() == 0.
    with pytest.raises(ValueError, match="splits"):
        CrossTeacher.from_jsonl(path, SimpleNamespace(train_tasks=tasks[1:]), output)
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="different JSONL"):
        CrossTeacher.from_jsonl(path, bundle, output)
