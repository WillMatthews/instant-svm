"""Fit a post-training intercept from independent development tasks.

python -m experiments.v3_calibrate --fit dev.npz --test ood40.npz --out results/calibration.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler

# Fixed before evaluation. Keep the original boundary when there's little
# evidence for changing it or either type of error substantially worsens.
FRACTIONS = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0)
MAX_DROP = 0.02
MIN_GAIN = 0.001


def load(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        data = {
            k: z[k].astype(float)
            for k in ("scores", "labels", "weights", "background", "bias")
        }
        for key in ("groups", "family_id"):
            if key in z:
                data["groups"] = z[key]
                break
    s, y = data["scores"], data["labels"]
    n = len(s)
    if (
        s.ndim != 2
        or y.shape != s.shape
        or not n
        or not np.isin(y, [-1, 0, 1, 2]).all()
    ):
        raise ValueError(
            "Expected scores and labels of equal shape with codes -1/0/1/2"
        )
    if not np.array_equal(np.isnan(s), y == -1) or np.isinf(s).any():
        raise ValueError("NaN scores and -1 labels must mark identical padding")
    if not ((y == 1).any(axis=1) & (y == 0).any(axis=1)).all():
        raise ValueError("Each task needs positives and hard negatives")
    for k in ("weights", "background", "bias"):
        x = data[k]
        if (
            x.ndim != (1 if k == "bias" else 2)
            or len(x) != n
            or not x.size
            or not np.isfinite(x).all()
        ):
            raise ValueError(f"Invalid {k} array")
    if "groups" in data and data["groups"].shape != (n,):
        raise ValueError("Expected one group per task")
    return data


def features(background, weights, bias):
    """Inference inputs exclude the task's evaluation texts and labels."""
    norm = np.linalg.norm(weights, axis=1)
    summary = np.column_stack(
        (
            bias,
            norm,
            background.mean(1),
            background.std(1),
            (background > 0).mean(1),
            np.quantile(background, [0.05, 0.25, 0.5, 0.75, 0.95], axis=1).T,
        )
    )
    direction = weights / np.maximum(norm[:, None], 1e-12)
    return summary, direction


def fit_predict(train, target, valid):
    stats, directions = train
    scaler = StandardScaler().fit(stats)

    def design(x):
        # Give the unit direction the same total scale as the summary block,
        # avoiding hundreds of independently standardized noisy coordinates.
        return np.column_stack(
            (scaler.transform(x[0]).clip(-4, 4), x[1] * np.sqrt(stats.shape[1]))
        )

    model = Ridge(alpha=0.1 * len(target)).fit(design((stats, directions)), target)
    predicted = model.predict(design(valid))
    # Bound extrapolation for prompts far outside development support.
    return np.clip(predicted, *np.quantile(target, [0.025, 0.975]))


def metrics(data, shift):
    y = data["labels"]
    pred = data["scores"] + np.broadcast_to(shift, (len(y),))[:, None] > 0
    hits = (pred & (y == 1)).sum(1)
    positives, total = (y == 1).sum(1), pred.sum(1)
    return {
        "f1": float(np.mean(2 * hits / (positives + total))),
        "precision": float(np.mean(hits / np.maximum(total, 1))),
        "recall": float(np.mean(hits / positives)),
        "hn_acc": float(np.mean((~pred & (y == 0)).sum(1) / (y == 0).sum(1))),
    }


def choose(data, shifts):
    """Compare shrinkage levels on out-of-fold development predictions only."""
    base = metrics(data, 0.0)
    curve = [{"fraction": f, **metrics(data, f * shifts)} for f in FRACTIONS]
    eligible = [
        r
        for r in curve
        if all(r[k] >= base[k] - MAX_DROP for k in ("recall", "hn_acc"))
    ]
    best = max(r["f1"] for r in eligible)
    # Prefer the smallest adjustment within 0.1 percentage point of best.
    return next(r["fraction"] for r in eligible if r["f1"] >= best - MIN_GAIN), curve


def fit(dev, test_features):
    s, y = dev["scores"], dev["labels"]
    x = features(dev["background"], dev["weights"], dev["bias"])
    # Equal class weight prevents high-prevalence families from dominating.
    target = -0.5 * sum(
        np.nanmean(np.where(y == code, s, np.nan), axis=1) for code in (0, 1)
    )
    n = len(target)
    groups = dev.get("groups")
    folds = min(5, n if groups is None else len(np.unique(groups)))
    if folds < 2:
        raise ValueError("At least two development groups are required")
    splitter = KFold(folds) if groups is None else GroupKFold(folds)
    predictions = {key: np.zeros(n) for key in ("global", "learned")}
    for train, valid in splitter.split(s, groups=groups):
        predictions["global"][valid] = target[train].mean()
        predictions["learned"][valid] = fit_predict(
            tuple(a[train] for a in x), target[train], tuple(a[valid] for a in x)
        )
    raw = {
        "global": float(target.mean()),
        "learned": fit_predict(x, target, test_features),
    }
    adjusted, selection = {}, {}
    for key, shifts in predictions.items():
        fraction, curve = choose(dev, shifts)
        adjusted[key] = fraction * raw[key]
        selection[key] = {"fraction": fraction, "curve": curve}
    return (
        adjusted,
        raw,
        {"n_tasks": n, "folds": folds, "grouped": groups is not None, **selection},
    )


def evaluate(dev, test):
    if dev["weights"].shape[1] != test["weights"].shape[1]:
        raise ValueError("Classifier dimensions differ")
    if (
        "groups" in dev
        and "groups" in test
        and np.intersect1d(dev["groups"], test["groups"]).size
    ):
        raise ValueError("Development and test groups overlap")
    x = features(test["background"], test["weights"], test["bias"])
    adjusted, raw, selection = fit(dev, x)
    variants = {
        "unshifted": 0.0,
        **adjusted,
        "global_full": raw["global"],
        "learned_full": raw["learned"],
    }
    # Rank statistics are invariant to a task-wide intercept. Compute once.
    auc = float(
        np.mean(
            [
                roc_auc_score(y[y >= 0] == 1, s[y >= 0])
                for s, y in zip(test["scores"], test["labels"], strict=True)
            ]
        )
    )
    report = {}
    for name, shift in variants.items():
        report[name] = {
            **metrics(test, shift),
            "auc": auc,
            "mean_shift": float(np.mean(shift)),
            "std_shift": float(np.std(shift)),
        }
    return {
        "development": selection,
        "n_test": len(test["labels"]),
        "test": report,
        "learned_shifts": adjusted["learned"].tolist(),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for flag in ("fit", "test", "out"):
        ap.add_argument(f"--{flag}", type=Path, required=True)
    args = ap.parse_args()
    if args.fit.resolve() == args.test.resolve():
        ap.error("Use disjoint development and test tasks")
    report = evaluate(load(args.fit), load(args.test))
    report.update(fit_path=str(args.fit), test_path=str(args.test))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["test"], indent=2))


if __name__ == "__main__":
    main()
