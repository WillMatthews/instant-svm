"""Compare CPU prompt compilation in float and dynamic int8 on OOD-40."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from torch.ao.quantization import quantize_dynamic

from experiments.v3_eval import index, read, summarize
from instant_svm.model import InstantSVMHypernet


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, default=Path("checkpoints/v2.pt"))
    ap.add_argument("--out", type=Path, default=Path("results/v3_cpu.json"))
    args = ap.parse_args()
    torch.set_num_threads(2)
    tasks = read("ood40")
    texts = {}
    ids, y, _ = index(tasks, texts)
    ck = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    cfg = ck["config"]
    path = Path(".cache_multitask/v3_cpu.npz")

    digest = hashlib.sha256(
        json.dumps([cfg["embed_model"], cfg["text_prefix"], list(texts)]).encode()
    ).hexdigest()
    if path.exists() and np.load(path)["digest"].item() == digest:
        vectors = np.load(path)["vectors"]
    else:
        enc = SentenceTransformer(cfg["embed_model"], device="cpu")
        vectors = enc.encode(
            [cfg["text_prefix"] + s for s in texts],
            normalize_embeddings=True,
            batch_size=32,
            show_progress_bar=False,
        )
        del enc
        path.parent.mkdir(exist_ok=True)
        np.savez(path, digest=digest, vectors=vectors)
    net = InstantSVMHypernet(
        cfg["backbone_model"], cfg["target_dim"], hidden_mult=cfg["hidden_mult"]
    )
    net.load_state_dict(ck["state_dict"])
    del ck
    net.use_cone_centering = cfg["use_cone_centering"]
    net.eval()
    desc = [cfg["desc_prefix"] + t["descriptions"][0] for t in tasks]
    result = {
        "checkpoint": str(args.checkpoint),
        "threads": torch.get_num_threads(),
        "engine": torch.backends.quantized.engine,
    }
    for mode in ("float", "batched", "ffn", "int8"):
        if mode == "ffn":
            from torch.ao.quantization import default_dynamic_qconfig

            config = {
                k: default_dynamic_qconfig
                for k, m in net.encoder.named_modules()
                if isinstance(m, torch.nn.Linear)
                and "attention" not in k
                and "pooler" not in k
            }
            assert len(config) == 24
            quantize_dynamic(net.encoder, config, dtype=torch.qint8, inplace=True)
        if mode == "int8":
            quantize_dynamic(
                net.encoder, {torch.nn.Linear}, dtype=torch.qint8, inplace=True
            )
        durations = []
        net.generate_svm(desc[0])
        scores = []
        batch = 8 if mode == "batched" else 1
        for start_idx in range(0, len(desc), batch):
            start = perf_counter()
            planes = net.generate_svms(desc[start_idx : start_idx + batch])
            durations.append((perf_counter() - start) * 1000 / len(planes))
            for plane in planes:
                scores.append(plane.score(vectors[ids[len(scores)]]))
        scores = np.where(y < 0, np.nan, np.array(scores))
        result[mode] = {
            **summarize({"scores": scores, "labels": y}),
            "median_ms": median(durations),
        }
        if mode == "float":
            original = scores
        else:
            result[mode]["flips"] = int(((scores > 0) != (original > 0)).sum())
            result[mode]["labels"] = int((y >= 0).sum())
    print(result)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
