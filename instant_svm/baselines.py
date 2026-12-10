"""Prior-work baselines evaluated with exactly the same data and metrics as train.py.

write-a-classifier  Elhoseiny et al. (ICCV 2013), regression formulation: closed-form ridge
                    regression from the frozen prompt embedding to each training task's
                    supervised LinearSVC parameters (w*, b*). Alpha selected on held-out
                    validation tasks, never on OOD.

Ba et al. (2015)-style end-to-end prediction is a train.py run with
--no-residual --trainable-layers 0 (frozen encoder, MLP emits (w, b) directly).

Usage:
  uv run python -m instant_svm.baselines --synthetic-jsonl data/synthetic_gated_2k.jsonl \
      --device cuda --metrics-out results/baseline_write_a_classifier.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from benchmark_separability import get_prefixes
from instant_svm.datasets_builder import (
    load_or_build_multitask_bundle,
    load_or_build_synthetic_bundle,
    merge_bundles,
)
from instant_svm.model import GeneratedSVM
from instant_svm.train import (
    evaluate_ood_tasks,
    evaluate_task_subset,
    evaluate_val_baselines,
    precompute_ood_tasks,
)


class RidgeClassifierPredictor:
    """Maps prompt embedding e -> (w, b) = A^T [e; 1] (Write-a-Classifier regression)."""

    def __init__(self, embedder: SentenceTransformer, A: np.ndarray) -> None:
        self.embedder = embedder
        self.A = A  # (D + 1, D + 1)

    def generate_svms(self, descriptions, embed_model: str = "", device=None, **_) -> list[GeneratedSVM]:
        E = self.embedder.encode(descriptions, normalize_embeddings=True, show_progress_bar=False)
        E1 = np.hstack([E, np.ones((len(E), 1), dtype=E.dtype)])
        out = E1 @ self.A
        return [GeneratedSVM(w=o[:-1].astype(np.float32), b=float(o[-1]), description=d) for o, d in zip(out, descriptions)]


def fit_ridge(E: np.ndarray, T: np.ndarray, alpha: float) -> np.ndarray:
    E1 = np.hstack([E, np.ones((len(E), 1), dtype=E.dtype)]).astype(np.float64)
    reg = alpha * np.eye(E1.shape[1])
    reg[-1, -1] = 0.0  # do not penalise the intercept
    return np.linalg.solve(E1.T @ E1 + reg, E1.T @ T.astype(np.float64)).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embed-model", default="intfloat/e5-base-v2")
    ap.add_argument("--synthetic-jsonl", type=Path, required=True)
    ap.add_argument("--no-public", action="store_true")
    ap.add_argument("--max-per-class", type=int, default=80)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0, 100.0])
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--metrics-out", type=Path, default=None)
    args = ap.parse_args()

    text_prefix, desc_prefix = get_prefixes(args.embed_model)
    bundle = load_or_build_synthetic_bundle(
        jsonl_path=args.synthetic_jsonl, embed_model=args.embed_model, text_prefix=text_prefix,
        device=args.device, seed=args.seed,
    )
    if not args.no_public:
        pub = load_or_build_multitask_bundle(
            embed_model=args.embed_model, text_prefix=text_prefix, max_per_class=args.max_per_class,
            device=args.device, seed=args.seed,
        )
        bundle = merge_bundles(pub, bundle)

    val_synth = [t for t in bundle.val_tasks if t.source == "synthetic"]
    select_tasks = val_synth or bundle.val_tasks
    embedder = SentenceTransformer(args.embed_model, device=args.device)

    # One regression row per (task, paraphrase): target is that task's supervised SVM.
    descs, targets = [], []
    for t in bundle.train_tasks:
        tgt = np.concatenate([t.oracle_w, [t.oracle_b]]).astype(np.float32)
        for d in t.descriptions:
            descs.append(desc_prefix + d)
            targets.append(tgt)
    E = embedder.encode(descs, normalize_embeddings=True, show_progress_bar=False, batch_size=128)
    T = np.stack(targets)
    print(f"Ridge regression: {len(E)} rows from {len(bundle.train_tasks)} train tasks")

    device = torch.device(args.device)
    best = None
    for alpha in args.alphas:
        model = RidgeClassifierPredictor(embedder, fit_ridge(E, T, alpha))
        val = evaluate_task_subset(model, select_tasks, bundle.embeddings, bundle.val_pool_indices,
                                   args.embed_model, desc_prefix, device)
        score = 0.5 * val["f1"] + 0.5 * val["auc"]  # same selection rule as train.py
        print(f"alpha={alpha:<7g} val F1={val['f1']:.3f} AUC={val['auc']:.3f} HN={val['hn_acc']:.3f} cos={val['w_cos']:+.3f}")
        if best is None or score > best[0]:
            best = (score, alpha, model, val)

    _, alpha, model, val = best
    ood_cache = precompute_ood_tasks(embedder, text_prefix=text_prefix, desc_prefix=desc_prefix)
    ood, rows = evaluate_ood_tasks(model, ood_cache, desc_prefix=desc_prefix, device=device)
    baselines = evaluate_val_baselines(embedder, select_tasks, bundle.embeddings, bundle.val_pool_indices, desc_prefix)
    print(f"\nSelected alpha={alpha}  val F1={val['f1']:.3f} AUC={val['auc']:.3f} | "
          f"OOD AUC={ood['ood_auc']:.3f} F1={ood['ood_f1']:.3f} HN={ood['ood_hn_acc']:.3f}")

    if args.metrics_out:
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(json.dumps({
            "run_name": "baseline_write_a_classifier", "alpha": alpha, "val_baselines": baselines,
            "val_select": val, "ood": ood, "ood_rows": rows,
        }, indent=2))


if __name__ == "__main__":
    main()
