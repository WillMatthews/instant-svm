"""Cross-encoder baseline: score (description, text) jointly with one transformer.

The upper-bound counterpart to the hypernet: no single-hyperplane bottleneck, but one forward pass
per (description, text) pair at inference instead of a dot product. Trained on the same synthetic tasks,
excluding validation families and held-out phrasing tasks.

    uv run python -u -m instant_svm.cross_encoder --steps 3000 --output checkpoints/cross_e5base.pt
    uv run python -m instant_svm.bench --model cross --checkpoint checkpoints/cross_e5base.pt
"""

from __future__ import annotations

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from instant_svm.bench import ROOT, print_summary, run_all
from instant_svm.datasets_builder import synthetic_splits
from instant_svm.gpu import limit_gpu

NEG_TEMPLATE = "Anything that does NOT match this: {desc}"


class CrossEncoder(nn.Module):
    def __init__(self, base: str, max_len: int = 160):
        super().__init__()
        self.base, self.max_len = base, max_len
        self.tok = AutoTokenizer.from_pretrained(base)
        self.enc = AutoModel.from_pretrained(base)
        self.head = nn.Linear(self.enc.config.hidden_size, 1)

    def forward(self, descs: list[str], texts: list[str], device) -> torch.Tensor:
        b = self.tok(["query: " + d for d in descs], ["passage: " + t for t in texts], padding=True,
                     truncation="longest_first", max_length=self.max_len, return_tensors="pt").to(device)
        h = self.enc(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(pooled).squeeze(-1)


class CrossEncoderScorer:
    def __init__(self, checkpoint: Path, device: str, batch: int = 256):
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.seed = ck.get("seed")
        self.model = CrossEncoder(ck["config"]["base"], ck["config"]["max_len"])
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(device).eval()
        self.device, self.batch = device, batch

    @torch.no_grad()
    def score(self, items):
        pairs = [(d, t) for d, texts in items for t in texts]
        # Group similar sequence lengths to reduce padding during large teacher runs.
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        out = []
        for i in range(0, len(pairs), self.batch):
            chunk = [pairs[j] for j in order[i:i + self.batch]]
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.device.startswith("cuda")):
                out.append(self.model([d for d, _ in chunk], [t for _, t in chunk], self.device).float().cpu())
        flat = np.empty(len(pairs), dtype=np.float32)
        if out:
            flat[order] = torch.cat(out).numpy()
        res, k = [], 0
        for _, texts in items:
            res.append(flat[k:k + len(texts)])
            k += len(texts)
        return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jsonl", type=Path, default=ROOT / "data/synthetic_gated_v2_final.jsonl")
    ap.add_argument("--base", default="intfloat/e5-base-v2")
    ap.add_argument("--output", type=Path, default=ROOT / "checkpoints/cross_e5base.pt")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--tasks-per-step", type=int, default=16)
    ap.add_argument("--n-pos", type=int, default=4)
    ap.add_argument("--n-hneg", type=int, default=3)
    ap.add_argument("--n-eneg", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--negation-prob", type=float, default=0.05)
    ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--skip-bench", action="store_true", help="Only train a teacher for distillation")
    ap.add_argument("--val-limit", type=int, default=300, help="val tasks for the final bench (speed)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    limit_gpu(args.device)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    tasks, val_tasks = synthetic_splits(args.jsonl, args.seed)
    if len(tasks) < args.tasks_per_step:
        raise ValueError(f"--tasks-per-step cannot exceed {len(tasks)} training tasks")
    all_pos = [t for r in tasks for t in r["positives"]]
    print(f"Training cross-encoder on {len(tasks)} tasks (excluded {len(val_tasks)} val + held-out)")

    model = CrossEncoder(args.base, args.max_len).to(args.device)
    use_cuda = args.device.startswith("cuda")
    if use_cuda:
        model.enc.gradient_checkpointing_enable()  # fits the 4.5 GB shared-GPU budget
    opt = torch.optim.AdamW([
        {"params": model.enc.parameters(), "lr": args.lr},
        {"params": model.head.parameters(), "lr": args.lr * 50},
    ], weight_decay=0.01)
    warm = max(1, args.steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (args.steps - s) / max(1, args.steps - warm)))
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    t0 = time.perf_counter()
    model.train()
    for step in range(1, args.steps + 1):
        descs, texts, ys = [], [], []
        for r in random.sample(tasks, args.tasks_per_step):
            desc = random.choice(r["descriptions"])
            pos = random.sample(r["positives"], min(args.n_pos, len(r["positives"])))
            # Family rules include complements. Unrelated background can be positive.
            n_easy = args.n_eneg if r["family_id"] is None else 0
            n_hard = args.n_hneg + args.n_eneg - n_easy
            negatives = random.sample(r["hard_negatives"], min(n_hard, len(r["hard_negatives"])))
            if n_easy:
                pos_set = set(r["positives"])
                candidates = random.sample(all_pos, min(len(all_pos), n_easy * 3))
                negatives.extend([t for t in candidates if t not in pos_set][:n_easy])
            items = [(t, 1.0) for t in pos] + [(t, 0.0) for t in negatives]
            if random.random() < args.negation_prob:
                desc = NEG_TEMPLATE.format(desc=desc)
                items = [(t, 1.0 - y) for t, y in items]
            for t, y in items:
                descs.append(desc); texts.append(t); ys.append(y)
        y = torch.tensor(ys, device=args.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            logits = model(descs, texts, args.device)
        loss = F.binary_cross_entropy_with_logits(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        if step % 100 == 0:
            mem = torch.cuda.max_memory_allocated() / 2**30 if use_cuda else 0
            print(f"[step {step}/{args.steps}] loss={loss.item():.4f} {time.perf_counter() - t0:.0f}s peak={mem:.2f}GiB",
                  flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": {"base": args.base, "max_len": args.max_len},
                "steps": args.steps, "seed": args.seed}, args.output)
    print(f"Saved {args.output}")

    if args.skip_bench:
        return

    model.eval()
    scorer = CrossEncoderScorer.__new__(CrossEncoderScorer)
    scorer.model, scorer.device, scorer.batch = model, args.device, 256
    res = run_all(scorer, args.jsonl, args.val_limit, args.seed)
    print_summary(f"cross-encoder {args.base}", res)
    out = ROOT / f"results/bench_{args.output.stem}.json"
    out.write_text(json.dumps({"model": "cross", "checkpoint": str(args.output), **res}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
