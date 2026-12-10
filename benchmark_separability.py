"""Feasibility benchmark: test linear SVM separability on frozen text embeddings (CPU-only)."""

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import time
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC, SVC
from tabulate import tabulate

from tasks_data import TASKS, TaskSpec

DEFAULT_MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "BAAI/bge-small-en-v1.5",
    "sentence-transformers/all-mpnet-base-v2",
]


def get_prefixes(model_name: str) -> tuple[str, str]:
    """Return (text_prefix, desc_prefix) for models trained with asymmetric prefixes."""
    low = model_name.lower()
    if "e5-" in low:
        return "passage: ", "query: "
    if "modernbert-embed" in low or "nomic-embed" in low:
        return "search_document: ", "search_query: "
    return "", ""


@dataclass
class MethodMetrics:
    acc: float
    f1: float
    auc: float
    hard_neg_acc: float


def best_threshold(scores: np.ndarray, y: np.ndarray) -> float:
    """Find threshold maximizing F1 on training fold."""
    candidates = np.unique(scores)
    if len(candidates) == 1:
        return float(candidates[0])
    mids = (candidates[:-1] + candidates[1:]) / 2.0
    best_t, best_f1 = float(mids[0]), -1.0
    for t in mids:
        preds = (scores >= t).astype(int)
        score = f1_score(y, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return best_t


def fit_best_linear_svc(X_train: np.ndarray, y_train: np.ndarray) -> LinearSVC:
    """Select C on inner 3-fold CV and fit LinearSVC."""
    best_c, best_score = 1.0, -1.0
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    for c in (0.1, 0.5, 1.0, 5.0, 10.0):
        fold_f1s = []
        for tr, va in inner.split(X_train, y_train):
            clf = LinearSVC(C=c, class_weight="balanced", dual="auto", max_iter=5000, random_state=42)
            clf.fit(X_train[tr], y_train[tr])
            fold_f1s.append(f1_score(y_train[va], clf.predict(X_train[va]), zero_division=0))
        mean_f1 = float(np.mean(fold_f1s))
        if mean_f1 > best_score:
            best_score = mean_f1
            best_c = c
    clf = LinearSVC(C=best_c, class_weight="balanced", dual="auto", max_iter=5000, random_state=42)
    clf.fit(X_train, y_train)
    return clf


def fit_best_rbf_svc(X_train: np.ndarray, y_train: np.ndarray) -> SVC:
    """Select C on inner 3-fold CV and fit RBF-kernel SVC."""
    best_c, best_score = 2.0, -1.0
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    for c in (0.5, 2.0, 10.0):
        fold_f1s = []
        for tr, va in inner.split(X_train, y_train):
            clf = SVC(C=c, kernel="rbf", class_weight="balanced", random_state=42)
            clf.fit(X_train[tr], y_train[tr])
            fold_f1s.append(f1_score(y_train[va], clf.predict(X_train[va]), zero_division=0))
        mean_f1 = float(np.mean(fold_f1s))
        if mean_f1 > best_score:
            best_score = mean_f1
            best_c = c
    clf = SVC(C=best_c, kernel="rbf", class_weight="balanced", random_state=42)
    clf.fit(X_train, y_train)
    return clf


def evaluate_task(
    model,
    task: TaskSpec,
    text_prefix: str = "",
    desc_prefix: str = "",
) -> tuple[dict[str, MethodMetrics], float, list[tuple[str, str]]]:
    texts = task.positives + task.hard_negatives + task.easy_negatives
    y = np.array(
        [1] * len(task.positives)
        + [0] * len(task.hard_negatives)
        + [0] * len(task.easy_negatives),
        dtype=int,
    )
    # Subtype: 2=pos, 1=hard_neg, 0=easy_neg (for stratified splits)
    subtype = np.array(
        [2] * len(task.positives)
        + [1] * len(task.hard_negatives)
        + [0] * len(task.easy_negatives),
        dtype=int,
    )

    prefixed_texts = [text_prefix + t for t in texts] if text_prefix else texts
    X = model.encode(prefixed_texts, normalize_embeddings=True, show_progress_bar=False)
    desc_vec = model.encode([desc_prefix + task.description], normalize_embeddings=True, show_progress_bar=False)[0]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    method_names = [
        "NaiveCos(t=0)",
        "NaiveCos(tuned_b)",
        "16-shot LinearSVC",
        "Full LinearSVC",
        "Full RBF-SVC",
    ]
    all_preds: dict[str, np.ndarray] = {m: np.zeros(len(y), dtype=int) for m in method_names}
    all_scores: dict[str, np.ndarray] = {m: np.zeros(len(y), dtype=float) for m in method_names}

    # For 16-shot, average metrics across 5 random draws per fold.
    fewshot_metrics: list[MethodMetrics] = []
    rng = np.random.default_rng(42)

    for tr_idx, te_idx in skf.split(X, subtype):
        X_tr, y_tr, sub_tr = X[tr_idx], y[tr_idx], subtype[tr_idx]
        X_te, y_te, sub_te = X[te_idx], y[te_idx], subtype[te_idx]

        # 1 & 2. Naive cosine similarity with task description
        cos_tr = X_tr @ desc_vec
        cos_te = X_te @ desc_vec
        all_scores["NaiveCos(t=0)"][te_idx] = cos_te
        all_preds["NaiveCos(t=0)"][te_idx] = (cos_te >= 0.0).astype(int)

        t_star = best_threshold(cos_tr, y_tr)
        all_scores["NaiveCos(tuned_b)"][te_idx] = cos_te
        all_preds["NaiveCos(tuned_b)"][te_idx] = (cos_te >= t_star).astype(int)

        # 3. 16-shot LinearSVC (8 pos + 4 hard_neg + 4 easy_neg)
        pos_pool = np.where(sub_tr == 2)[0]
        hneg_pool = np.where(sub_tr == 1)[0]
        eneg_pool = np.where(sub_tr == 0)[0]
        for _ in range(5):
            sample = np.concatenate([
                rng.choice(pos_pool, size=8, replace=False),
                rng.choice(hneg_pool, size=4, replace=False),
                rng.choice(eneg_pool, size=4, replace=False),
            ])
            clf16 = LinearSVC(C=1.0, class_weight="balanced", dual="auto", max_iter=5000, random_state=42)
            clf16.fit(X_tr[sample], y_tr[sample])
            s16 = clf16.decision_function(X_te)
            p16 = (s16 >= 0.0).astype(int)
            hn_mask = sub_te == 1
            fewshot_metrics.append(
                MethodMetrics(
                    acc=float(accuracy_score(y_te, p16)),
                    f1=float(f1_score(y_te, p16, zero_division=0)),
                    auc=float(roc_auc_score(y_te, s16)),
                    hard_neg_acc=float(np.mean(p16[hn_mask] == 0)),
                )
            )

        # 4. Full LinearSVC
        lin_clf = fit_best_linear_svc(X_tr, y_tr)
        lin_s = lin_clf.decision_function(X_te)
        all_scores["Full LinearSVC"][te_idx] = lin_s
        all_preds["Full LinearSVC"][te_idx] = (lin_s >= 0.0).astype(int)

        # 5. Full RBF-SVC
        rbf_clf = fit_best_rbf_svc(X_tr, y_tr)
        rbf_s = rbf_clf.decision_function(X_te)
        all_scores["Full RBF-SVC"][te_idx] = rbf_s
        all_preds["Full RBF-SVC"][te_idx] = (rbf_s >= 0.0).astype(int)

    results: dict[str, MethodMetrics] = {}
    hard_neg_mask = subtype == 1
    for m in method_names:
        if m == "16-shot LinearSVC":
            results[m] = MethodMetrics(
                acc=float(np.mean([fm.acc for fm in fewshot_metrics])),
                f1=float(np.mean([fm.f1 for fm in fewshot_metrics])),
                auc=float(np.mean([fm.auc for fm in fewshot_metrics])),
                hard_neg_acc=float(np.mean([fm.hard_neg_acc for fm in fewshot_metrics])),
            )
        else:
            preds = all_preds[m]
            scores = all_scores[m]
            results[m] = MethodMetrics(
                acc=float(accuracy_score(y, preds)),
                f1=float(f1_score(y, preds, zero_division=0)),
                auc=float(roc_auc_score(y, scores)),
                hard_neg_acc=float(np.mean(preds[hard_neg_mask] == 0)),
            )

    # Measure alignment between full LinearSVC normal vector w* and embed(description)
    full_clf = fit_best_linear_svc(X, y)
    w_star = full_clf.coef_[0]
    w_norm = w_star / (np.linalg.norm(w_star) + 1e-12)
    alignment = float(w_norm @ desc_vec)

    # Collect Full LinearSVC mistakes on hard negatives or positives
    mistakes: list[tuple[str, str]] = []
    lin_preds = all_preds["Full LinearSVC"]
    for i, (pred, true, sub) in enumerate(zip(lin_preds, y, subtype)):
        if pred != true:
            kind = "FN (missed pos)" if sub == 2 else ("FP (hard neg)" if sub == 1 else "FP (easy neg)")
            mistakes.append((kind, texts[i]))

    return results, alignment, mistakes


def main() -> None:
    # Strictly force CPU when running the local feasibility benchmark CLI.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from sentence_transformers import SentenceTransformer

    parser = argparse.ArgumentParser(description="Benchmark linear SVM separability on frozen embeddings.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="HuggingFace SentenceTransformer model names to benchmark",
    )
    parser.add_argument(
        "--show-errors",
        action="store_true",
        help="Print misclassified examples for Full LinearSVC",
    )
    args = parser.parse_args()

    summary_rows = []

    for model_name in args.models:
        print(f"\n{'=' * 78}")
        print(f"Model: {model_name} (CPU-only)")
        print(f"{'=' * 78}")

        t0 = time.perf_counter()
        model = SentenceTransformer(model_name, device="cpu")
        load_s = time.perf_counter() - t0

        # Measure throughput on all unique texts
        all_unique = list({
            txt
            for task in TASKS
            for txt in (task.positives + task.hard_negatives + task.easy_negatives)
        })
        t1 = time.perf_counter()
        sample_embs = model.encode(all_unique, normalize_embeddings=True, show_progress_bar=False)
        enc_s = time.perf_counter() - t1
        dim = sample_embs.shape[1]
        tps = len(all_unique) / max(enc_s, 1e-6)
        print(f"Loaded in {load_s:.1f}s | dim={dim} | CPU throughput: {tps:.1f} texts/sec ({len(all_unique)} texts in {enc_s:.2f}s)\n")

        per_task_rows = []
        agg: dict[str, list[MethodMetrics]] = {}
        alignments: list[float] = []

        text_prefix, desc_prefix = get_prefixes(model_name)

        for task in TASKS:
            res, align, mistakes = evaluate_task(model, task, text_prefix=text_prefix, desc_prefix=desc_prefix)
            alignments.append(align)
            for m, metrics in res.items():
                agg.setdefault(m, []).append(metrics)

            per_task_rows.append([
                task.name,
                f"{res['NaiveCos(tuned_b)'].f1:.3f} / {res['NaiveCos(tuned_b)'].hard_neg_acc:.2f}",
                f"{res['16-shot LinearSVC'].f1:.3f} / {res['16-shot LinearSVC'].hard_neg_acc:.2f}",
                f"{res['Full LinearSVC'].f1:.3f} / {res['Full LinearSVC'].hard_neg_acc:.2f}",
                f"{res['Full RBF-SVC'].f1:.3f} / {res['Full RBF-SVC'].hard_neg_acc:.2f}",
                f"{res['Full LinearSVC'].auc:.3f}",
                f"{align:+.2f}",
            ])

            if args.show_errors and mistakes:
                print(f"  [{task.name}] Full LinearSVC errors ({len(mistakes)}/{len(task.positives)+len(task.hard_negatives)+len(task.easy_negatives)}):")
                for kind, txt in mistakes[:6]:
                    print(f"    - {kind}: {txt}")

        print(
            tabulate(
                per_task_rows,
                headers=[
                    "Task",
                    "NaiveCos(b*) F1/HN",
                    "16-shot Lin F1/HN",
                    "Full LinSVM F1/HN",
                    "Full RBF F1/HN",
                    "Lin AUC",
                    "cos(w*,d)",
                ],
                tablefmt="github",
            )
        )

        # Print macro averages across all 5 tasks
        print("\nMacro-average across all 5 tasks:")
        macro_rows = []
        for m, mlist in agg.items():
            macro_rows.append([
                m,
                f"{np.mean([x.acc for x in mlist]):.3f}",
                f"{np.mean([x.f1 for x in mlist]):.3f}",
                f"{np.mean([x.auc for x in mlist]):.3f}",
                f"{np.mean([x.hard_neg_acc for x in mlist]):.3f}",
            ])
        print(
            tabulate(
                macro_rows,
                headers=["Method", "Acc", "F1", "ROC-AUC", "Hard-Neg Acc"],
                tablefmt="github",
            )
        )
        print(f"Mean cos(w*_SVM, embed(description)) = {np.mean(alignments):+.3f}")

        summary_rows.append([
            model_name.split("/")[-1],
            dim,
            f"{tps:.0f} txt/s",
            f"{np.mean([x.f1 for x in agg['NaiveCos(tuned_b)']]):.3f}",
            f"{np.mean([x.f1 for x in agg['16-shot LinearSVC']]):.3f}",
            f"{np.mean([x.f1 for x in agg['Full LinearSVC']]):.3f}",
            f"{np.mean([x.hard_neg_acc for x in agg['Full LinearSVC']]):.3f}",
            f"{np.mean([x.f1 for x in agg['Full RBF-SVC']]):.3f}",
            f"{np.mean(alignments):+.2f}",
        ])

    print(f"\n{'=' * 78}")
    print("OVERALL MODEL COMPARISON (Macro-average over 5 tasks)")
    print(f"{'=' * 78}")
    print(
        tabulate(
            summary_rows,
            headers=[
                "Model",
                "Dim",
                "CPU Speed",
                "NaiveCos F1",
                "16-shot F1",
                "LinSVM F1",
                "LinSVM HN-Acc",
                "RBF-SVM F1",
                "cos(w*,d)",
            ],
            tablefmt="github",
        )
    )


if __name__ == "__main__":
    main()
