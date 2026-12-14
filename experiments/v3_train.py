"""GPU sweep with shared frozen representations and matched student batches."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from sentence_transformers import SentenceTransformer

from instant_svm.datasets_builder import synthetic_splits
from instant_svm.distill import _digest, margin_loss
from instant_svm.model import InstantSVMHypernet, batch_logits, compute_hypernet_loss

BASE = "intfloat/e5-base-v2"
POOL = Path("data/pool.jsonl")
CK = Path("checkpoints")
BATCH = 96


def rows(name):
    return [json.loads(s) for s in Path(name).read_text().splitlines()]


def embed(texts):
    enc = SentenceTransformer(BASE, device="cuda")
    return enc.encode(
        ["passage: " + s for s in texts],
        batch_size=384,
        normalize_embeddings=True,
        show_progress_bar=False,
    )


def dataset(tasks, path):
    """Index each distinct passage once, preserving teacher order within classes."""
    texts = {}
    counts = []
    ids = []
    for t in tasks:
        pos, neg = t["positives"], t["hard_negatives"]
        ids.append([texts.setdefault(x, len(texts)) for x in pos + neg])
        counts.append([len(pos), len(neg)])
    print("Embedding", len(texts), "unique texts", flush=True)
    table = np.zeros((len(ids), max(map(len, ids))), np.int32)
    for i, indices in enumerate(ids):
        table[i, : len(indices)] = indices
    np.savez(
        path,
        ids=table,
        counts=counts,
        x=embed(list(texts)),
        digest=_digest(POOL),
        legacy=_digest(Path("data/legacy.jsonl")),
    )


def get_teacher(tasks, counts, width):
    with np.load(CK / "teacher.npz") as f:
        assert f["sha256"].item() == _digest(POOL)
        assert np.array_equal(f["task_ids"], [t["task_id"] for t in tasks])
        assert np.array_equal(np.diff(f["offsets"]), counts.sum(1))
        result = np.full((len(tasks), width), np.nan, np.float32)
        result[np.arange(width) < counts.sum(1)[:, None]] = f["scores"]
        return result


def large_student():
    net = InstantSVMHypernet(
        "intfloat/e5-large-v2", 768, hidden_mult=0, dropout=0.2, prior_name=BASE
    )
    net.use_cone_centering = True
    return net.cuda()


def student(scratch=False):
    net = InstantSVMHypernet(BASE, 768, hidden_mult=0, dropout=0.2)
    if not scratch:
        net.load_state_dict(
            torch.load(CK / "v2.pt", map_location="cpu", weights_only=True)[
                "state_dict"
            ]
        )
    net.use_cone_centering = True
    return net.cuda()


def epoch_batches(size, passes, rng):
    """Complete shuffles with just the final minibatch padded from the next pass."""
    count = math.ceil(size * passes / BATCH) * BATCH
    return np.concatenate(
        [rng.permutation(size) for _ in range(math.ceil(count / size))]
    )[:count].reshape(-1, BATCH)


def mixture_batch(rng, n, boundaries, proportions, batch_size=BATCH):
    """Draw a source and a row within that source independently per batch slot."""
    ends = np.array([0, *boundaries, n])
    if (
        len(ends) != 4
        or len(proportions) != 3
        or np.any(np.diff(ends) <= 0)
        or not np.isclose(sum(proportions), 1.0)
        or min(proportions) < 0
    ):
        raise ValueError("Invalid mixture boundaries or probabilities")
    source = np.searchsorted(
        np.cumsum(proportions)[:-1], rng.random(batch_size), side="right"
    )
    return ends[source] + (rng.random(batch_size) * np.diff(ends)[source]).astype(int)


def ranking_loss(w, delta_w, x):
    """All 100 positive-negative comparisons per rule, independent of intercept."""
    scores = torch.einsum("bd,bnd->bn", w, x).float()
    pos, neg = scores.chunk(2, dim=1)
    pairwise = torch.nn.functional.softplus(neg[:, None, :] - pos[:, :, None]).mean()
    return (
        pairwise
        + 0.002 * w.float().square().mean()
        + 0.02 * delta_w.float().square().mean()
    )


def run(
    name,
    data,
    seed=42,
    steps=800,
    mix=0.0,
    fraction=1.0,
    scratch=False,
    weight=0.0,
    temperature=1.0,
    filtered=False,
    passes=0,
    proportions=None,
    boundaries=None,
    ranking=False,
):
    tasks, n, ids, counts, vectors, targets = data
    if proportions is not None and (passes or mix or fraction != 1.0):
        raise ValueError("Three-way sampling cannot be combined with other samplers")
    if ranking and weight:
        raise ValueError("Ranking runs exclude teacher supervision")
    rng = np.random.default_rng(seed)
    batches = None
    if passes:
        assert fraction == 1 and not mix
        batches = epoch_batches(n, passes, rng)
        steps = len(batches)
    torch.manual_seed(seed)
    net = large_student() if name == "large" else student(scratch)
    if scratch:
        net.set_bg_mean(vectors[: int(ids[:n].max()) + 1].mean(0))
    groups = [[], [], []]
    for key, p in net.named_parameters():
        groups[
            0 if key.startswith("encoder.") else 1 if key.startswith("residual_") else 2
        ].append(p)
    rates = [2e-5 if scratch else 5e-6, 1e-2, 5e-4 if scratch else 1e-4]
    opt = torch.optim.AdamW(
        [
            {"params": g, "lr": r, "weight_decay": 0 if i == 1 else 0.01}
            for i, (g, r) in enumerate(zip(groups, rates))
        ],
        fused=True,
    )

    def schedule(i):
        return min(1, (i + 1) / (0.1 * steps)) * (
            0.525 + 0.475 * math.cos(math.pi * max(0, i - 0.1 * steps) / (0.9 * steps))
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, schedule)
    y = torch.tensor([[1.0] * 10 + [0.0] * 10], device="cuda").expand(BATCH, -1)
    net.train()
    if net.prior_encoder is not None:
        net.prior_encoder.eval()
    start = time.monotonic()
    for step in range(1, steps + 1):
        if proportions is not None:
            idx = mixture_batch(rng, n, boundaries, proportions)
        else:
            idx = (
                batches[step - 1]
                if passes
                else rng.integers(0, int(n * fraction) // 8 * 8, BATCH)
            )
        if mix:
            mask = rng.random(BATCH) < mix
            idx[mask] = rng.integers(n, len(tasks), mask.sum())
        desc = [
            "query: " + tasks[i]["descriptions"][int(j * len(tasks[i]["descriptions"]))]
            for i, j in zip(idx, rng.random(BATCH))
        ]
        size = counts[idx]
        cols = (rng.random((BATCH, 2, 10)) * size[:, :, None]).astype(int)
        cols[:, 1] += size[:, 0, None]
        cols = cols.reshape(BATCH, -1)
        x = vectors[torch.as_tensor(ids[idx[:, None], cols], device="cuda")]
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            w, b = net(**net.tokenize(desc, "cuda"))
            if ranking:
                loss = ranking_loss(w, net._last_delta_w, x)
            else:
                logits = batch_logits(w, b, x)
                loss, _ = compute_hypernet_loss(
                    w,
                    b,
                    x,
                    y,
                    l2_weight=0.002,
                    delta_w=net._last_delta_w,
                    delta_reg_weight=0.02,
                    logits=logits,
                    collect_metrics=False,
                )
                if weight:
                    teacher = torch.as_tensor(
                        targets[idx[:, None], cols], device="cuda"
                    )
                    loss = loss + weight * margin_loss(
                        logits, y, teacher / temperature, filtered
                    )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        scheduler.step()
        if step % 200 == 0 or step == steps:
            print(
                name, step, loss.item(), round(time.monotonic() - start, 2), flush=True
            )
            if not torch.isfinite(loss):
                raise ValueError(name)
    path = CK / (name + ".safetensors")
    save_file(net.state_dict(), path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--large-only", action="store_true")
    group.add_argument("--coverage-only", action="store_true")
    args = parser.parse_args()
    tasks, _ = synthetic_splits(POOL)
    n = len(tasks)
    legacy = Path("data/legacy.jsonl")
    tasks.extend(rows(legacy))
    cache = CK / "embeddings.npz"
    if not cache.exists():
        dataset(tasks, cache)
    with np.load(cache) as f:
        assert f["digest"].item() == _digest(POOL) and f["legacy"].item() == _digest(
            legacy
        )
        ids, counts, vectors = f["ids"], f["counts"], torch.from_numpy(f["x"]).cuda()
    assert len(ids) == len(tasks) and counts.min() > 0
    data = [tasks, n, ids, counts, vectors, None]
    plans = {
        "control": {},
        "quarter": {"fraction": 0.25},
        "mixed": {"mix": 0.25},
        "scratch": {"scratch": True},
        "long": {"steps": 1600},
        "control17": {"seed": 17},
        "control91": {"seed": 91},
        "teacher": {"weight": 0.02},
        "soft": {"weight": 0.02, "temperature": 2.0},
        "light": {"weight": 0.005},
        "filtered": {"weight": 0.02, "filtered": True},
        "teacher17": {"weight": 0.02, "seed": 17},
        "teacher91": {"weight": 0.02, "seed": 91},
    }
    if args.large_only:
        plans = {"large": {"scratch": True}}
    if args.coverage_only:
        plans = {
            "coverage": {"passes": 2},
            "coverage_teacher": {"passes": 2, "weight": 0.02},
            "scratch_teacher": {"scratch": True, "weight": 0.02},
        }
    for name, kw in plans.items():
        if (CK / (name + ".safetensors")).exists():
            continue
        if "weight" in kw and data[-1] is None:
            deadline = time.monotonic() + 3600
            while not (CK / "teacher.npz").exists():
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        "Run experiments/v3_teacher.sh to build the cache"
                    )
                time.sleep(5)
            data[-1] = get_teacher(tasks[:n], counts[:n], ids.shape[1])
        run(name, data, **kw)


if __name__ == "__main__":
    main()
