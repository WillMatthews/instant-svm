"""Interactive / CLI demo: describe a detector in text -> get SVM weights -> score texts."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer

from instant_svm.model import InstantSVMHypernet


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a zero-shot SVM from a text description and score texts.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/instant_svm_best.pt"))
    parser.add_argument("--description", required=True, help="Natural-language task description")
    parser.add_argument("--texts", nargs="+", required=True, help="Texts to score with the generated SVM")
    parser.add_argument("--save-svm", type=Path, default=None, help="Optional JSON path to export (w, b) weights")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]

    hypernet = InstantSVMHypernet(
        backbone_name=cfg["backbone_model"],
        target_dim=cfg["target_dim"],
        hidden_mult=cfg.get("hidden_mult", 2),
        dropout=cfg.get("dropout", 0.1),
        pooling=cfg.get("pooling", "mean"),
        use_residual_w=cfg.get("use_residual_w", False),
    )
    hypernet.use_cone_centering = cfg.get("use_cone_centering", False)
    hypernet.load_state_dict(ckpt["state_dict"], strict=False)
    hypernet.eval()

    svm = hypernet.generate_svm(
        cfg.get("desc_prefix", "") + args.description,
        embed_model=cfg["embed_model"],
        device="cpu",
    )
    svm.description = args.description

    if args.save_svm is not None:
        svm.save(args.save_svm)
        print(f"Exported SVM weights ({len(svm.w)} dims + bias) to {args.save_svm}")

    embedder = SentenceTransformer(cfg["embed_model"], device="cpu")
    text_prefix = cfg.get("text_prefix", "")
    embs = embedder.encode(
        [text_prefix + t for t in args.texts],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    scores = svm.score(embs)
    preds = svm.predict(embs)

    print(f"\nTask: {args.description}")
    print(f"Generated SVM: ||w||={float((svm.w ** 2).sum() ** 0.5):.2f}, b={svm.b:+.3f}\n")
    for txt, sc, pred in zip(args.texts, scores, preds):
        tag = "+1 (MATCH)" if pred == 1 else "-1 (NO)   "
        print(f"  [{tag}] score={sc:+6.2f} | {txt}")


if __name__ == "__main__":
    main()
