"""Phrasing-robustness eval: how much does zero-shot quality drop when a task is described
in a non-template style instead of the canonical "Detect when a piece of text ..." form?

Two task sets:
  * ood   - the 5 curated tasks in tasks_data.py (pos + hard neg + easy neg), with hand-written
            rephrasings in evals/phrasings_ood.json.
  * heldout - N tasks sampled from a gated synthetic JSONL, rephrased by an LLM into several styles
            (cached in evals/phrasings_heldout.jsonl). These tasks must be excluded from training.

Usage:
    uv run python -m instant_svm.eval_phrasing --generate   # first run: builds the held-out set (~$0.30)
    uv run python -m instant_svm.eval_phrasing
"""

from __future__ import annotations

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics import f1_score, roc_auc_score
from tabulate import tabulate

from instant_svm.model import InstantSVMHypernet
from tasks_data import TASKS as OOD_TASKS

HELDOUT_STYLES = {
    "label": "a bare category label of 1-3 words, as on a dashboard (e.g. 'Refund requests')",
    "terse_lower": "a terse all-lowercase fragment someone would type quickly, maybe with a slash or abbreviation",
    "typo": "a casual instruction containing one or two realistic typos",
    "colleague": "a conversational request to a colleague asking them to find these messages",
    "question": "a yes/no question about a single message that does NOT start with 'Is this' or 'Does this'",
    "persona": "a sentence giving the speaker's role or product context, then what they want caught",
    "pos_neg": "an explicit 'positive: ... / negative: ...' spec naming what counts and what does not",
    "exclusion": "a short rule of the form 'X, but not Y' or 'X except Y', where Y is a near-miss",
}

REPHRASE_PROMPT = """A text classifier detects the following:
"{idea}"
Canonical description: "{desc}"

Rewrite the description in each style below. Keep the meaning identical (same positives, same
negatives). Do NOT start any rewrite with "Detect", "Check", "Identify", "Text that", or "Is this".

Styles:
{styles}

Return STRICT JSON mapping each style key to one string: {{{keys}}}
"""


def load_hypernet(ckpt_path: Path, device: str) -> tuple[InstantSVMHypernet, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    net = InstantSVMHypernet(
        backbone_name=cfg["backbone_model"],
        target_dim=cfg["target_dim"],
        hidden_mult=cfg.get("hidden_mult", 2),
        dropout=cfg.get("dropout", 0.1),
        pooling=cfg.get("pooling", "mean"),
        use_residual_w=cfg.get("use_residual_w", False),
        prior_name=cfg.get("prior_model"),
        n_planes=cfg.get("n_planes", 1),
    )
    net.use_cone_centering = cfg.get("use_cone_centering", False)
    net.load_state_dict(ckpt["state_dict"], strict=False)
    return net.to(device).eval(), cfg


def build_heldout(gated_path: Path, out_path: Path, n: int, seed: int) -> None:
    from instant_svm.data_gen import USAGE, chat_json

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise SystemExit("Set OPENAI_API_KEY to build the held-out phrasing set.")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    rows = [json.loads(l) for l in gated_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    sample = random.Random(seed).sample(rows, n)
    styles = "\n".join(f"- {k}: {v}" for k, v in HELDOUT_STYLES.items())
    keys = ", ".join(f'"{k}": "..."' for k in HELDOUT_STYLES)

    def one(rec: dict) -> dict | None:
        try:
            resp = chat_json(
                REPHRASE_PROMPT.format(idea=rec["idea"], desc=rec["descriptions"][0], styles=styles, keys=keys),
                model="gpt-6-luna", api_key=api_key, base_url=base_url, reasoning_effort="low",
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] rephrase failed: {exc}")
            return None
        phr = {k: resp[k].strip() for k in HELDOUT_STYLES if isinstance(resp.get(k), str) and resp[k].strip()}
        return {
            "idea": rec["idea"],
            "canonical": rec["descriptions"][0],
            "phrasings": phr,
            "positives": rec["positives"],
            "hard_negatives": rec["hard_negatives"],
        }

    with ThreadPoolExecutor(max_workers=20) as pool:
        out = [r for r in pool.map(one, sample) if r is not None]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"Wrote {len(out)} held-out tasks to {out_path} | LLM usage: {USAGE}")


def evaluate(net, cfg, embedder, tasks: list[dict], device: str) -> dict[str, list[dict]]:
    """tasks: [{name, canonical, phrasings{style: text}, X, y, hn_mask}] -> per-style metric rows."""
    dp = cfg.get("desc_prefix", "")
    per_style: dict[str, list[dict]] = defaultdict(list)
    for t in tasks:
        styles = {"canonical": t["canonical"], **t["phrasings"]}
        with torch.no_grad():
            svms = net.generate_svms([dp + d for d in styles.values()], device=device)
        for style, svm in zip(styles, svms):
            s = svm.score(t["X"])
            pred = (s >= 0).astype(int)
            per_style[style].append({
                "task": t["name"],
                "auc": float(roc_auc_score(t["y"], s)),
                "f1": float(f1_score(t["y"], pred, zero_division=0)),
                "hn_acc": float(np.mean(pred[t["hn_mask"]] == 0)),
            })
    return per_style


def summarise(per_style: dict[str, list[dict]]) -> tuple[list[list], dict]:
    base = {r["task"]: r for r in per_style["canonical"]}
    rows, summary = [], {}
    for style, rs in per_style.items():
        auc = float(np.mean([r["auc"] for r in rs]))
        f1 = float(np.mean([r["f1"] for r in rs]))
        hn = float(np.mean([r["hn_acc"] for r in rs]))
        d_auc = float(np.mean([r["auc"] - base[r["task"]]["auc"] for r in rs]))
        d_f1 = float(np.mean([r["f1"] - base[r["task"]]["f1"] for r in rs]))
        summary[style] = {"n": len(rs), "auc": auc, "f1": f1, "hn_acc": hn, "d_auc": d_auc, "d_f1": d_f1}
        rows.append([style, len(rs), f"{auc:.3f}", f"{d_auc:+.3f}", f"{f1:.3f}", f"{d_f1:+.3f}", f"{hn:.2f}"])
    nonc = [s for s in summary if s != "canonical"]
    summary["_all_rephrased"] = {
        k: float(np.mean([summary[s][k] for s in nonc])) for k in ("auc", "f1", "hn_acc", "d_auc", "d_f1")
    }
    a = summary["_all_rephrased"]
    rows.append(["ALL rephrased (mean)", "", f"{a['auc']:.3f}", f"{a['d_auc']:+.3f}", f"{a['f1']:.3f}",
                 f"{a['d_f1']:+.3f}", f"{a['hn_acc']:.2f}"])
    return rows, summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", type=Path, default=Path("checkpoints/instant_svm_best.pt"))
    ap.add_argument("--ood-phrasings", type=Path, default=Path("evals/phrasings_ood.json"))
    ap.add_argument("--heldout", type=Path, default=Path("evals/phrasings_heldout.jsonl"))
    ap.add_argument("--gated", type=Path, default=Path("data/synthetic_gated_v2.jsonl"))
    ap.add_argument("--n-heldout", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--generate", action="store_true", help="(Re)build the LLM-rephrased held-out set")
    ap.add_argument("--output", type=Path, default=Path("results/phrasing_robustness.json"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if args.generate or not args.heldout.exists():
        build_heldout(args.gated, args.heldout, args.n_heldout, args.seed)

    net, cfg = load_hypernet(args.checkpoint, args.device)
    embedder = SentenceTransformer(cfg["embed_model"], device=args.device)
    tp = cfg.get("text_prefix", "")

    def embed(texts: list[str]) -> np.ndarray:
        return embedder.encode([tp + t for t in texts], normalize_embeddings=True,
                               batch_size=256, show_progress_bar=False).astype(np.float32)

    ood_phr = json.loads(args.ood_phrasings.read_text(encoding="utf-8"))
    ood = []
    for t in OOD_TASKS:
        texts = t.positives + t.hard_negatives + t.easy_negatives
        y = np.array([1] * len(t.positives) + [0] * (len(t.hard_negatives) + len(t.easy_negatives)))
        hn = np.zeros(len(texts), bool)
        hn[len(t.positives): len(t.positives) + len(t.hard_negatives)] = True
        ood.append({"name": t.name, "canonical": t.description, "phrasings": ood_phr[t.name],
                    "X": embed(texts), "y": y, "hn_mask": hn})

    held = []
    for r in (json.loads(l) for l in args.heldout.read_text(encoding="utf-8").splitlines() if l.strip()):
        texts = r["positives"] + r["hard_negatives"]
        y = np.array([1] * len(r["positives"]) + [0] * len(r["hard_negatives"]))
        held.append({"name": r["idea"], "canonical": r["canonical"], "phrasings": r["phrasings"],
                     "X": embed(texts), "y": y, "hn_mask": y == 0})

    headers = ["Style", "n", "AUC", "ΔAUC", "F1@0", "ΔF1", "HN acc"]
    results = {"checkpoint": str(args.checkpoint)}
    for name, tasks in (("ood", ood), (f"heldout{len(held)}", held)):
        rows, summ = summarise(evaluate(net, cfg, embedder, tasks, args.device))
        print(f"\n== {name} ({len(tasks)} tasks) ==")
        print(tabulate(rows, headers=headers, tablefmt="github"))
        results[name] = summ
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
