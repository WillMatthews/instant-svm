"""Calibrate the zero decision threshold after training without altering rankings.

    python -m instant_svm.calibration --checkpoint checkpoints/instant_svm_v2.pt \
        --development-jsonl evals/phrasings_heldout.jsonl --output results/calibration_v2.json

This designates the specified tasks as development data for the calibrated
model. Only OOD5 and OOD40 are evaluated as test sets. The objective is macro
F1 on canonical prompts. The adjusted margins are not probabilities.

To deploy, read bias_shift from the report and apply shift_bias(svm, bias_shift)
once to each compiled classifier before saving it.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from instant_svm.bench import HypernetScorer, _task, load_ood5, load_ood40
from instant_svm.model import GeneratedSVM


def shift_bias(svm: GeneratedSVM, bias_shift: float) -> GeneratedSVM:
    """Fold the same offset into every plane. Logsumexp also shifts by this amount."""
    if not np.isfinite(bias_shift):
        raise ValueError("bias_shift must be finite")
    b = np.asarray(svm.b) + bias_shift
    return replace(svm, b=float(b) if b.ndim == 0 else b)


def fit_bias_shift(scores: list[np.ndarray], labels: list[np.ndarray]) -> float:
    """Exact macro-F1 sweep. Each task contributes equally, irrespective of size.

    At each unique score the threshold crosses a block of tied examples.
    Adding up per-task changes in F1 yields the global curve in O(N log N).
    Prefer the original boundary when tied, otherwise use an interval midpoint.
    """
    cuts, deltas = [], []
    for s, y in zip(scores, labels, strict=True):
        s, y = np.asarray(s, dtype=np.float64), np.asarray(y)
        if s.ndim != 1 or s.shape != y.shape or not np.isfinite(s).all() or set(y) != {0, 1}:
            raise ValueError("Each task needs finite scores and aligned labels from both classes")
        order = np.argsort(-s)
        tp = np.cumsum(y[order])
        f1 = 2 * tp / (np.arange(1, len(s) + 1) + tp[-1])
        cuts.extend(-s[order])
        deltas.extend(np.diff(f1, prepend=0))
    if not cuts:
        raise ValueError("At least one development task is required")
    # A score s becomes positive as the bias shift passes -s.
    boundaries, index = np.unique(cuts, return_inverse=True)
    objective = np.cumsum(np.bincount(index, weights=deltas))
    # Leave enough room to fold the all-positive case into a float32 bias.
    above_max = boundaries[-1] + 1e-5 * max(1., abs(boundaries[-1]))
    candidates = np.r_[(boundaries[:-1] + boundaries[1:]) / 2, above_max]
    baseline_index = np.searchsorted(boundaries, 0) - 1
    if baseline_index >= 0 and objective[baseline_index] >= objective.max() - 1e-10:
        return 0.0
    best = candidates[objective >= objective.max() - 1e-10]
    return float(best[np.argmin(abs(best))])


def load_development(path: Path) -> list[dict]:
    tasks = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            desc = row.get("canonical") or row["descriptions"][0]
            tasks.append(_task(row["idea"], desc, {}, row["positives"], row["hard_negatives"],
                               row.get("easy_negatives", [])))
    return tasks


def summarize(tasks: list[dict], scores: list[np.ndarray], shift: float) -> dict:
    rows = []
    for task, raw in zip(tasks, scores, strict=True):
        s = np.asarray(raw, dtype=np.float64) + shift
        y, hn = task["y"], task["hn"]
        pred = s > 0
        tp = y[pred].sum()
        rows.append({
            "auc": roc_auc_score(y, s),
            "f1": 2 * tp / (pred.sum() + y.sum()),
            "precision": tp / max(1, pred.sum()),
            "recall": tp / y.sum(),
            "hn_acc": np.mean(~pred[hn]) if hn.any() else np.nan,
        })
    metrics = {}
    for key in rows[0]:
        values = [r[key] for r in rows if np.isfinite(r[key])]
        metrics[key] = float(np.mean(values)) if values else None
    return metrics


def experiment(scorer, development: list[dict], test_sets: dict[str, list[dict]]) -> dict:
    """Compile once per task. No test labels or scores participate in fitting."""
    def normalize(text):
        return " ".join(text.casefold().split())

    def keys(tasks):
        return {normalize(x) for t in tasks for x in [t["name"], t["canonical"], *t["texts"]]}

    dev_keys = keys(development)
    for name, tasks in test_sets.items():
        if dev_keys.intersection(keys(tasks)):
            raise ValueError(f"Development task or example overlaps {name}")

    def score(tasks):
        return scorer.score([(t["canonical"], t["texts"]) for t in tasks])

    dev_scores = score(development)
    shift = fit_bias_shift(dev_scores, [t["y"] for t in development])

    def compare(tasks, scores):
        return {"n_tasks": len(tasks), "baseline": summarize(tasks, scores, 0),
                "adjusted": summarize(tasks, scores, shift)}

    return {"bias_shift": shift, "development": compare(development, dev_scores),
            "test": {name: compare(tasks, score(tasks)) for name, tasks in test_sets.items()}}


def main():
    import torch
    from instant_svm.gpu import limit_gpu

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--development-jsonl", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    limit_gpu(args.device)
    scorer = HypernetScorer(args.checkpoint, args.device)
    report = experiment(scorer, load_development(args.development_jsonl),
                        {"ood5": load_ood5(), "ood40": load_ood40()})
    report.update(checkpoint=str(args.checkpoint), development_jsonl=str(args.development_jsonl))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(args.output.read_text())


if __name__ == "__main__":
    main()
