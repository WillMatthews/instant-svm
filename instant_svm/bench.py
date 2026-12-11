"""Shared benchmark for any (description, texts) -> scores model.

Eval sets (none are trained on):
  ood5     the 5 curated tasks in tasks_data.py, with 10 hand-written phrasings each
  ood40    40 hand-written tasks in evals/ood_v2/*.json (pos / hard neg / easy neg), 10 phrasings each
  heldout  200 synthetic v2 tasks with 8 LLM phrasings (evals/phrasings_heldout.jsonl)
  val      the 890 v2 validation tasks that training holds out (canonical description only)

A scorer is any object with  score(items) -> list[np.ndarray]  where items is a list of
(description, texts) pairs; a score > 0 means "positive" (this fixes the F1 threshold).

    uv run python -m instant_svm.bench --model hypernet --checkpoint checkpoints/instant_svm_v2.pt
"""

from __future__ import annotations

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
VAL_CACHE_META = ROOT / ".cache_multitask"


# ----------------------------------------------------------------------------- eval sets
def _task(name, canonical, phrasings, pos, hneg, eneg=()):
    texts = list(pos) + list(hneg) + list(eneg)
    y = np.array([1] * len(pos) + [0] * (len(hneg) + len(eneg)))
    hn = np.zeros(len(texts), bool)
    hn[len(pos): len(pos) + len(hneg)] = True
    return {"name": name, "canonical": canonical, "phrasings": dict(phrasings), "texts": texts, "y": y, "hn": hn}


def load_ood5() -> list[dict]:
    import sys
    sys.path.insert(0, str(ROOT))
    from tasks_data import TASKS

    phr = json.loads((ROOT / "evals/phrasings_ood.json").read_text())
    return [_task(t.name, t.description, phr[t.name], t.positives, t.hard_negatives, t.easy_negatives) for t in TASKS]


def load_ood40() -> list[dict]:
    out = []
    for f in sorted((ROOT / "evals/ood_v2").glob("part_*.json")):
        for t in json.loads(f.read_text()):
            out.append(_task(t["name"], t["description"], t["phrasings"], t["positives"], t["hard_negatives"],
                             t["easy_negatives"]))
    return out


def load_heldout() -> list[dict]:
    rows = [json.loads(l) for l in (ROOT / "evals/phrasings_heldout.jsonl").read_text().splitlines() if l.strip()]
    return [_task(r["idea"], r["canonical"], r["phrasings"], r["positives"], r["hard_negatives"]) for r in rows]


def val_ideas(jsonl: Path) -> set[str]:
    """Ideas of the validation tasks train.py holds out, read from its embedding-cache metadata."""
    want = None
    for meta in VAL_CACHE_META.glob("synth_*.json"):
        m = json.loads(meta.read_text())
        ideas = {t["phrase"] for t in m["val_tasks"]}
        if len(ideas) == 890:
            want = ideas
            break
    if want is None:
        raise SystemExit("No cached v2 synthetic bundle found; run instant_svm.train once on the v2 data.")
    return want


def load_val(jsonl: Path, limit: int | None = None) -> list[dict]:
    ideas = val_ideas(jsonl)
    out = []
    for l in jsonl.read_text().splitlines():
        r = json.loads(l)
        if r["idea"] in ideas:
            out.append(_task(r["idea"], r["descriptions"][0], {}, r["positives"], r["hard_negatives"]))
    out.sort(key=lambda t: t["name"])
    return out[:limit] if limit else out


# ----------------------------------------------------------------------------- scoring
def evaluate(scorer, tasks: list[dict], styles: bool = True) -> dict:
    items, keys = [], []
    for ti, t in enumerate(tasks):
        variants = {"canonical": t["canonical"], **(t["phrasings"] if styles else {})}
        for style, desc in variants.items():
            if desc:
                items.append((desc, t["texts"]))
                keys.append((ti, style))
    scores = scorer.score(items)
    per_style: dict[str, list[dict]] = defaultdict(list)
    for (ti, style), s in zip(keys, scores):
        t = tasks[ti]
        pred = (s > 0).astype(int)
        per_style[style].append({
            "task": t["name"],
            "auc": float(roc_auc_score(t["y"], s)),
            "f1": float(f1_score(t["y"], pred, zero_division=0)),
            "hn_acc": float(np.mean(pred[t["hn"]] == 0)) if t["hn"].any() else float("nan"),
        })
    summ = {st: {m: float(np.nanmean([r[m] for r in rs])) for m in ("auc", "f1", "hn_acc")} | {"n": len(rs)}
            for st, rs in per_style.items()}
    rephr = [st for st in summ if st != "canonical"]
    if rephr:
        summ["_rephrased"] = {m: float(np.mean([summ[st][m] for st in rephr])) for m in ("auc", "f1", "hn_acc")}
    summ["_per_task_canonical"] = per_style["canonical"]
    return summ


def run_all(scorer, jsonl: Path, val_limit: int | None = None) -> dict:
    res = {}
    sets = [("ood5", load_ood5()), ("ood40", load_ood40()), ("heldout", load_heldout()),
            ("val", load_val(jsonl, val_limit))]
    for name, tasks in sets:
        if not tasks:
            continue
        res[name] = evaluate(scorer, tasks, styles=(name != "val"))
        res[name]["_n_tasks"] = len(tasks)
    return res


def print_summary(label: str, res: dict) -> None:
    print(f"\n=== {label} ===")
    print(f"{'set':<9}{'tasks':>6}  {'canon AUC':>9} {'F1':>6} {'HN':>5}   {'rephr AUC':>9} {'F1':>6} {'HN':>5}")
    for name, r in res.items():
        c, p = r["canonical"], r.get("_rephrased")
        line = f"{name:<9}{r['_n_tasks']:>6}  {c['auc']:>9.3f} {c['f1']:>6.3f} {c['hn_acc']:>5.2f}"
        if p:
            line += f"   {p['auc']:>9.3f} {p['f1']:>6.3f} {p['hn_acc']:>5.2f}"
        print(line)


# ----------------------------------------------------------------------------- scorers
class HypernetScorer:
    def __init__(self, checkpoint: Path, device: str):
        import torch
        from sentence_transformers import SentenceTransformer

        from instant_svm.eval_phrasing import load_hypernet

        self.torch = torch
        self.net, self.cfg = load_hypernet(checkpoint, device)
        self.device = device
        self.embedder = SentenceTransformer(self.cfg["embed_model"], device=device)
        self._cache: dict[str, np.ndarray] = {}

    def _embed(self, texts: list[str]) -> np.ndarray:
        new = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if new:
            tp = self.cfg.get("text_prefix", "")
            E = self.embedder.encode([tp + t for t in new], normalize_embeddings=True, batch_size=256,
                                     show_progress_bar=False).astype(np.float32)
            self._cache.update(zip(new, E))
        return np.stack([self._cache[t] for t in texts])

    def generate(self, descs: list[str]) -> tuple[np.ndarray, np.ndarray]:
        dp = self.cfg.get("desc_prefix", "")
        W, B = [], []
        with self.torch.no_grad():
            for i in range(0, len(descs), 64):
                svms = self.net.generate_svms([dp + d for d in descs[i:i + 64]], device=self.device)
                W += [s.w for s in svms]
                B += [s.b for s in svms]
        return np.stack(W), np.array(B)

    def score(self, items):
        W, B = self.generate([d for d, _ in items])
        return [self._embed(texts) @ W[i] + B[i] for i, (_, texts) in enumerate(items)]


def make_scorer(kind: str, checkpoint: Path, device: str):
    if kind == "hypernet":
        return HypernetScorer(checkpoint, device)
    if kind == "cross":
        from instant_svm.cross_encoder import CrossEncoderScorer
        return CrossEncoderScorer(checkpoint, device)
    if kind == "weightgen":
        from instant_svm.weight_flow import WeightFlowScorer
        return WeightFlowScorer(checkpoint, device)
    raise SystemExit(f"unknown model kind {kind}")


def main() -> None:
    import torch

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="hypernet", choices=("hypernet", "cross", "weightgen"))
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--jsonl", type=Path, default=ROOT / "data/synthetic_gated_v2_final.jsonl")
    ap.add_argument("--val-limit", type=int, default=None)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from instant_svm.gpu import limit_gpu

    limit_gpu(args.device)
    res = run_all(make_scorer(args.model, args.checkpoint, args.device), args.jsonl, args.val_limit)
    print_summary(f"{args.model}: {args.checkpoint}", res)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"model": args.model, "checkpoint": str(args.checkpoint), **res}, indent=1))
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
