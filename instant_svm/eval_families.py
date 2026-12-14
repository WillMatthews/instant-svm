"""Check whether varying a rule on identical texts changes the right decisions.

python -m instant_svm.eval_families --jsonl data/families_pilot.jsonl \
    --checkpoints checkpoints/tiny_*.pt --output results/tiny_families.json

Family results use the validation split used for checkpoint selection. OOD-40
is evaluated separately. All checkpoints must use the same split and embedder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from instant_svm.bench import HypernetScorer, evaluate, load_ood40
from instant_svm.datasets_builder import synthetic_splits
from instant_svm.eval_phrasing import load_hypernet
from instant_svm.gpu import limit_gpu


def evaluate_families(scorer, tasks: list[dict]) -> dict:
    """Average examples within each rule pair, then pairs within each family."""
    families = defaultdict(list)
    for t in tasks:
        if t["family_id"] is not None:
            families[t["family_id"]].append(t)
    if not families:
        raise ValueError("No families in validation. Expected JSONL rows with family_id.")
    items = []
    supports = {}
    for key, group in families.items():
        texts = sorted(group[0]["positives"] + group[0]["hard_negatives"])
        supports[key] = texts
        for t in group:
            if sorted(t["positives"] + t["hard_negatives"]) != texts:
                raise ValueError(f"Rules in family {key} must label the same texts")
            items.extend((d, texts) for d in t["descriptions"])

    scores = iter(scorer.score(items))
    per_family = {}
    for key, group in families.items():
        stats, rules = defaultdict(list), []
        for t in group:
            pos = set(t["positives"])
            y = np.array([x in pos for x in supports[key]])
            canonical, *variants = [next(scores) for _ in t["descriptions"]]
            pred = canonical >= 0
            rules.append((y, pred))
            stats["auc"].append(roc_auc_score(y, canonical))
            stats["f1"].append(f1_score(y, pred, zero_division=0))
            if variants:
                stats["paraphrase_agreement"].append(np.mean((np.asarray(variants) >= 0) == pred))
                stats["paraphrase_f1"].append(np.mean([f1_score(y, s >= 0, zero_division=0) for s in variants]))
        for (y, p), (z, q) in combinations(rules, 2):
            correct = (p == y) & (q == z)
            changed = y != z
            if changed.all():
                stats["complement_both_correct"].append(correct.mean())
                stats["complement_flip_rate"].append((p != q).mean())
            elif changed.any():
                stats["changed_both_correct"].append(correct[changed].mean())
                stats["unchanged_both_correct"].append(correct[~changed].mean())
        per_family[key] = {k: float(np.mean(v)) for k, v in stats.items()}

    metrics = defaultdict(list)
    for record in per_family.values():
        for name, value in record.items():
            metrics[name].append(value)
    return {"n_families": len(families), "n_rules": sum(map(len, families.values())),
            **{name: float(np.mean(vals)) for name, vals in metrics.items()}}


def main():
    import torch

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jsonl", type=Path, required=True)
    ap.add_argument("--checkpoints", type=Path, nargs="+", default=[])
    ap.add_argument("--cross-checkpoint", type=Path, help="Also evaluate a teacher on the same held-out families")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if not args.checkpoints and not args.cross_checkpoint:
        ap.error("Provide --checkpoints and/or --cross-checkpoint")
    limit_gpu(args.device)
    _, val = synthetic_splits(args.jsonl, args.seed)
    with args.jsonl.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    out = {"jsonl": str(args.jsonl), "sha256": digest, "seed": args.seed, "models": {}}

    def record(ckpt, model):
        report = {"val": evaluate_families(model, val),
                  "ood40": evaluate(model, load_ood40(), styles=False)["canonical"]}
        out["models"][str(ckpt)] = report
        print(ckpt, report, flush=True)

    if args.cross_checkpoint:
        from instant_svm.cross_encoder import CrossEncoderScorer
        teacher = CrossEncoderScorer(args.cross_checkpoint, args.device, batch=64)
        if teacher.seed is not None and teacher.seed != args.seed:
            raise ValueError(f"Validation seed mismatch for {args.cross_checkpoint}")
        record(args.cross_checkpoint, teacher)
        del teacher

    scorer = None
    for ckpt in args.checkpoints:
        if scorer is None:
            scorer = HypernetScorer(ckpt, args.device)
        else:
            net, cfg = load_hypernet(ckpt, args.device)
            if any(cfg.get(k) != scorer.cfg.get(k) for k in ("embed_model", "text_prefix")):
                raise ValueError("Cached text embeddings cannot be reused across different embeddings or prefixes")
            scorer.net, scorer.cfg = net, cfg
        if scorer.cfg.get("training", {}).get("seed", args.seed) != args.seed:
            raise ValueError(f"Validation seed mismatch for {ckpt}")
        record(ckpt, scorer)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
