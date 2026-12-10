"""Qualitative zero-shot stress test & latency benchmark for a trained InstantSVMHypernet."""

from __future__ import annotations

import os
import sys

if "--device" not in sys.argv or (
    "--device" in sys.argv and sys.argv[sys.argv.index("--device") + 1] == "cpu"
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from instant_svm.model import InstantSVMHypernet

STRESS_CASES = [
    (
        "Detect when a piece of text is happy",
        [
            ("+1", "I just got the job offer and I can't stop smiling!"),
            ("+1", "Waking up to sunshine and fresh coffee feels amazing."),
            ("+1", "Yes!! We actually won the championship in overtime!"),
            ("-1", "I'm really not happy with how this turned out."),
            ("-1", "Oh fantastic, my flight just got delayed another four hours."),
            ("-1", "I didn't get the job offer and honestly I'm crushed."),
            ("-1", "The train arrives at platform four every twenty minutes."),
        ],
    ),
    (
        "Detect when a piece of text is NOT happy",
        [
            ("+1", "I'm really not happy with how this turned out."),
            ("+1", "I didn't get the job offer and honestly I'm crushed."),
            ("+1", "The train arrives at platform four every twenty minutes."),
            ("-1", "I just got the job offer and I can't stop smiling!"),
            ("-1", "So thrilled we finally pulled this off!"),
        ],
    ),
    (
        "Detect when a piece of text is talking about arranging a meeting or adjusting a meeting time, or cancelling a meeting",
        [
            ("+1", "Are you free for a quick sync tomorrow afternoon?"),
            ("+1", "Something came up—can we push our 1:1 back by half an hour?"),
            ("+1", "Let's cancel today's standup, nothing new to cover."),
            ("+1", "Running 10 minutes late, let's start our chat at 2:10."),
            ("-1", "The meeting went really well, everyone loved the prototype."),
            ("-1", "Here are my notes and action items from this morning's sync."),
            ("-1", "I need to cancel my gym membership before the end of the month."),
            ("-1", "Can we push the software release back by two weeks?"),
        ],
    ),
    (
        "Detect when a customer is asking for a refund or threatening to cancel their subscription",
        [
            ("+1", "This product arrived broken—please refund my card immediately."),
            ("+1", "If this billing bug isn't fixed by Friday I'm cancelling our account."),
            ("-1", "I love this subscription, definitely renewing for another year!"),
            ("-1", "Can you explain how annual vs monthly billing works?"),
            ("-1", "My refund came through this morning, thanks for the quick help!"),
        ],
    ),
    (
        "Detect when a message uses sarcasm or ironic praise to complain",
        [
            ("+1", "Oh wonderful, another two-hour layover in the middle of the night."),
            ("+1", "Just what I always dreamed of—spending Sunday debugging YAML."),
            ("-1", "What a wonderful evening, thank you so much for hosting us!"),
            ("-1", "My flight was delayed by two hours and I'm really frustrated."),
        ],
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run qualitative zero-shot stress tests and latency benchmark.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/instant_svm_best.pt"))
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()

    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["config"]

    hypernet = InstantSVMHypernet(
        backbone_name=cfg["backbone_model"],
        target_dim=cfg["target_dim"],
        hidden_mult=cfg.get("hidden_mult", 0),
        dropout=cfg.get("dropout", 0.2),
        pooling=cfg.get("pooling", "mean"),
        use_residual_w=cfg.get("use_residual_w", False),
    ).to(device)
    hypernet.use_cone_centering = cfg.get("use_cone_centering", False)
    hypernet.load_state_dict(ckpt["state_dict"], strict=False)
    hypernet.eval()

    embedder = SentenceTransformer(cfg["embed_model"], device=args.device)
    tp = cfg.get("text_prefix", "")
    dp = cfg.get("desc_prefix", "")

    _ = hypernet.generate_svm(dp + STRESS_CASES[0][0], device=device)
    t0 = time.perf_counter()
    for _ in range(10):
        svm_bench = hypernet.generate_svm(dp + STRESS_CASES[0][0], device=device)
    gen_ms = (time.perf_counter() - t0) / 10 * 1000

    rand_X = np.random.randn(10000, cfg["target_dim"]).astype(np.float32)
    t1 = time.perf_counter()
    _ = svm_bench.predict(rand_X)
    score_ms = (time.perf_counter() - t1) * 1000
    print(f"Checkpoint: {args.checkpoint} | SVM generation: {gen_ms:.2f} ms ({device}) | Scoring 10,000 embeddings: {score_ms:.2f} ms\n")

    total_right, total_n = 0, 0
    for prompt, cases in STRESS_CASES:
        svm = hypernet.generate_svm(dp + prompt, device=device)
        texts = [c[1] for c in cases]
        embs = embedder.encode([tp + s for s in texts], normalize_embeddings=True, show_progress_bar=False)
        scores = svm.score(embs)
        preds = svm.predict(embs)
        print(f'PROMPT: "{prompt}"  (||w||={np.linalg.norm(svm.w):.1f}, b={svm.b:+.2f})')
        for (exp, txt), sc, pr in zip(cases, scores, preds):
            ok = (exp == "+1" and pr == 1) or (exp == "-1" and pr == -1)
            total_right += int(ok)
            total_n += 1
            mark = "OK  " if ok else "MISS"
            print(f"  [{mark}] pred={pr:+d} (want {exp}) score={sc:+6.2f} | {txt}")
        print()

    print(f"Stress-test accuracy: {total_right}/{total_n} ({100 * total_right / total_n:.1f}%)")


if __name__ == "__main__":
    main()
