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
    parser.add_argument("--complement", action="store_true", help="Reverse the entire supplied rule")
    parser.add_argument("--bias-shift", type=float, default=0.0,
                        help="Calibration offset to apply to the final classifier before scoring or export")
    parser.add_argument("--int8-encoder", action="store_true",
                        help="Use dynamic int8 prompt compilation on CPU. Margins and rankings can change.")
    parser.add_argument("--probabilities", action="store_true",
                        help="Also print probabilities fitted on v3 calibration families, when available")
    args = parser.parse_args()
    if args.probabilities and (args.bias_shift or args.complement or args.int8_encoder):
        parser.error("Use --probabilities with the original full-precision margins.")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]

    if args.probabilities and not cfg.get("probability_map"):
        parser.error("This checkpoint has no probability calibration.")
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
    if args.int8_encoder:
        from torch.ao.quantization import quantize_dynamic
        quantize_dynamic(hypernet.encoder, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)

    svm = hypernet.generate_svm(
        cfg.get("desc_prefix", "") + args.description,
        embed_model=cfg["embed_model"],
        device="cpu",
    )
    svm.description = args.description
    if args.complement:
        svm = svm.complement()
    if args.bias_shift:
        from instant_svm.calibration import shift_bias
        svm = shift_bias(svm, args.bias_shift)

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
    preds = scores >= 0

    print(f"\nTask: {svm.description}")
    print(f"Generated SVM: ||w||={float((svm.w ** 2).sum() ** 0.5):.2f}, b={svm.b:+.3f}\n")
    if args.probabilities:
        from instant_svm.probabilities import ProbabilityMap
        probabilities = ProbabilityMap(**cfg["probability_map"]).predict(scores)
        print("Probability estimates assume the v3 calibration distribution. Decisions use the original margin.")
    for i, (txt, sc, pred) in enumerate(zip(args.texts, scores, preds)):
        tag = "+1 (MATCH)" if pred else "-1 (NO)   "
        extra = f" p={probabilities[i]:.3f}" if args.probabilities else ""
        print(f"  [{tag}] score={sc:+6.2f}{extra} | {txt}")


if __name__ == "__main__":
    main()
