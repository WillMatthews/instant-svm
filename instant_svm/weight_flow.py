"""Generative model over classifier weights: conditional flow matching in (w, b) space.

Target: each training task's supervised LinearSVC (w*, b*), normalised to ||w*|| = 1 (classification
depends only on direction and relative bias). Condition: a frozen hypernet's view of the description
(its pooled prompt embedding and its own predicted (w, b)). Sampling several classifiers per description
gives an ensemble mean (used as the classifier) and a spread (an uncertainty estimate).

--mode regress trains the same network to predict (w*, b*) directly, as a control.

    uv run python -u -m instant_svm.weight_flow --hypernet checkpoints/instant_svm_v2.pt --output checkpoints/wflow.pt
    uv run python -m instant_svm.bench --model weightgen --checkpoint checkpoints/wflow.pt
"""

from __future__ import annotations

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from instant_svm.bench import ROOT, HypernetScorer, load_heldout, load_ood40, print_summary, run_all, val_ideas
from instant_svm.gpu import limit_gpu
from instant_svm.model import _mean_pool

D = 768


# ----------------------------------------------------------------------------- conditioning
@torch.no_grad()
def featurize(net, descs: list[str], device: str, batch: int = 128) -> torch.Tensor:
    """c = [normalize(h), w_hat, b / ||w||] from a frozen hypernet; shape (N, 2*D + 1)."""
    feats = []
    for i in range(0, len(descs), batch):
        toks = net.tokenize(descs[i:i + batch], device, max_length=96)
        out = net.encoder(input_ids=toks["input_ids"], attention_mask=toks["attention_mask"])
        h = F.normalize(_mean_pool(out.last_hidden_state, toks["attention_mask"]), dim=-1)
        w, b = net(**toks)
        if w.dim() == 3:
            w, b = w[:, 0], b[:, 0]
        n = w.norm(dim=-1, keepdim=True)
        feats.append(torch.cat([h, w / n, b.unsqueeze(-1) / n], dim=-1).float().cpu())
    return torch.cat(feats)


def target(rec: dict) -> np.ndarray:
    w = np.asarray(rec["oracle_w"], np.float32)
    n = np.linalg.norm(w) + 1e-8
    return np.concatenate([w / n, [rec["oracle_b"] / n]]).astype(np.float32)


# ----------------------------------------------------------------------------- network
class VelocityNet(nn.Module):
    def __init__(self, cond_dim: int, z_dim: int = D + 1, width: int = 1536, depth: int = 4, mode: str = "flow"):
        super().__init__()
        self.mode, self.z_dim = mode, z_dim
        in_dim = cond_dim + (z_dim + 64 if mode == "flow" else 0)
        self.inp = nn.Linear(in_dim, width)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width))
            for _ in range(depth))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, z_dim))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    @staticmethod
    def t_embed(t: torch.Tensor) -> torch.Tensor:
        freqs = torch.exp(torch.linspace(0, math.log(1000.0), 32, device=t.device))
        ang = t[:, None] * freqs[None]
        return torch.cat([ang.sin(), ang.cos()], dim=-1)

    def forward(self, c, z=None, t=None):
        x = c if self.mode == "regress" else torch.cat([c, z, self.t_embed(t)], dim=-1)
        x = self.inp(x)
        for blk in self.blocks:
            x = x + blk(x)
        return self.out(x)

    @torch.no_grad()
    def sample(self, c: torch.Tensor, n_samples: int = 16, steps: int = 32) -> torch.Tensor:
        """Returns (N, S, z_dim). For mode=regress, S copies of the point prediction."""
        if self.mode == "regress":
            return self(c).unsqueeze(1).expand(-1, n_samples, -1)
        N = c.shape[0]
        cc = c.repeat_interleave(n_samples, 0)
        z = torch.randn(N * n_samples, self.z_dim, device=c.device) / math.sqrt(self.z_dim)
        for k in range(steps):
            t = torch.full((z.shape[0],), k / steps, device=c.device)
            z = z + self(cc, z, t) / steps
        return z.view(N, n_samples, -1)


# ----------------------------------------------------------------------------- scorer
class WeightFlowScorer(HypernetScorer):
    """Bench scorer: classifier = mean of sampled (w, b); also records per-description spread."""

    def __init__(self, checkpoint: Path, device: str, n_samples: int = 16):
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        super().__init__(Path(ck["hypernet"]), device)
        self.flow = VelocityNet(ck["cond_dim"], mode=ck["mode"], width=ck["width"], depth=ck["depth"])
        self.flow.load_state_dict(ck["state_dict"])
        self.flow.to(device).eval()
        self.n_samples = n_samples
        self.spread: dict[str, float] = {}

    def score(self, items):
        descs = [d for d, _ in items]
        dp = self.cfg.get("desc_prefix", "")
        c = featurize(self.net, [dp + d for d in descs], self.device).to(self.device)
        out = []
        for i in range(0, len(descs), 256):
            Z = self.flow.sample(c[i:i + 256], self.n_samples)
            W = F.normalize(Z[..., :D], dim=-1)
            mean = Z.mean(1)
            # spread: 1 - mean pairwise cosine between sampled directions
            G = W @ W.transpose(1, 2)
            S = W.shape[1]
            cos = (G.sum((1, 2)) - S) / (S * (S - 1))
            for j in range(mean.shape[0]):
                self.spread[descs[i + j]] = float(1 - cos[j])
            out.append(mean.cpu().numpy())
        Zm = np.concatenate(out)
        return [self._embed(texts) @ Zm[i, :D] + Zm[i, D] for i, (_, texts) in enumerate(items)]


# ----------------------------------------------------------------------------- training
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hypernet", type=Path, default=ROOT / "checkpoints/instant_svm_v2.pt")
    ap.add_argument("--jsonl", type=Path, default=ROOT / "data/synthetic_gated_v2_final.jsonl")
    ap.add_argument("--output", type=Path, default=ROOT / "checkpoints/wflow.pt")
    ap.add_argument("--mode", choices=("flow", "regress"), default="flow")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--width", type=int, default=1536)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--val-limit", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tasks", type=int, default=None, help="smoke tests only")
    ap.add_argument("--no-bench", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    limit_gpu(args.device)
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)

    excluded = val_ideas(args.jsonl)
    recs = [r for r in (json.loads(l) for l in args.jsonl.read_text().splitlines())
            if not r.get("heldout_phrasing_eval") and r["idea"] not in excluded]
    recs = recs[: args.max_tasks] if args.max_tasks else recs
    descs, tgt_idx, targets = [], [], []
    for i, r in enumerate(recs):
        targets.append(target(r))
        for d in r["descriptions"]:
            descs.append(d); tgt_idx.append(i)
    print(f"{len(recs)} tasks, {len(descs)} (description, w*) pairs")

    hs = HypernetScorer(args.hypernet, args.device)
    dp = hs.cfg.get("desc_prefix", "")
    t0 = time.perf_counter()
    C = featurize(hs.net, [dp + d for d in descs], args.device)
    print(f"featurized in {time.perf_counter() - t0:.0f}s; cond dim {C.shape[1]}")
    Zt = torch.from_numpy(np.stack(targets))
    idx = torch.tensor(tgt_idx)
    C, Zt, idx = C.to(args.device), Zt.to(args.device), idx.to(args.device)

    net = VelocityNet(C.shape[1], mode=args.mode, width=args.width, depth=args.depth).to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    net.train()
    for step in range(1, args.steps + 1):
        sel = torch.randint(0, C.shape[0], (args.batch,), device=args.device)
        c, z1 = C[sel], Zt[idx[sel]]
        if args.mode == "flow":
            z0 = torch.randn_like(z1) / math.sqrt(z1.shape[1])
            t = torch.rand(args.batch, device=args.device)
            zt = (1 - t[:, None]) * z0 + t[:, None] * z1
            loss = F.mse_loss(net(c, zt, t), z1 - z0) * z1.shape[1]
        else:
            loss = F.mse_loss(net(c), z1) * z1.shape[1]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 1000 == 0:
            print(f"[step {step}/{args.steps}] loss={loss.item():.4f} "
                  f"peak={(torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0) / 2**30:.2f}GiB",
                  flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "cond_dim": C.shape[1], "mode": args.mode, "width": args.width,
                "depth": args.depth, "hypernet": str(args.hypernet)}, args.output)
    print(f"saved {args.output}")

    del C, Zt, idx
    if args.no_bench:
        return
    torch.cuda.empty_cache()
    scorer = WeightFlowScorer(args.output, args.device)
    res = run_all(scorer, args.jsonl, args.val_limit)
    print_summary(f"weight-{args.mode}", res)
    # does the sample spread predict which tasks the classifier gets wrong?
    from scipy.stats import spearmanr
    unc = {}
    for name in ("ood40", "heldout"):
        if name not in res:
            continue
        rows = res[name]["_per_task_canonical"]
        tasks = {"ood40": load_ood40, "heldout": load_heldout}[name]()
        spread = [scorer.spread.get(t["canonical"], float("nan")) for t in tasks]
        auc = [r["auc"] for r in rows]
        rho = spearmanr(spread, auc).statistic
        unc[name] = float(rho)
        print(f"uncertainty: Spearman(spread, AUC) on {name} = {rho:+.3f} (negative = spread flags bad tasks)")
    out = ROOT / f"results/bench_{args.output.stem}.json"
    out.write_text(json.dumps({"model": f"weight-{args.mode}", "checkpoint": str(args.output), "uncertainty": unc, **res}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
