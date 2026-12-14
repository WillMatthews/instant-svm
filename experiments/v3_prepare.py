"""Prepare fixed training, validation, calibration and genre splits on the rental."""

import json
import random
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file

from instant_svm.composition import split_indices

DATA = Path("data")
REV = "04e67c65ff838238cf20b6184ddeb2f819d7f2aa"


def read(name):
    path = hf_hub_download(
        "willalexm/instant-svm-tasks",
        f"{name}/train-00000-of-00001.parquet",
        repo_type="dataset",
        revision=REV,
    )
    return pq.read_table(
        path,
        columns=["positives", "hard_negatives", "descriptions"]
        + (
            ["heldout_phrasing_eval"]
            if name == "gated"
            else ["family_id", "domain", "rule"]
        ),
    ).to_pylist()


def write(name, rows):
    with (DATA / (name + ".jsonl")).open("w") as f:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False), file=f)


def prepare():
    DATA.mkdir(exist_ok=True)
    Path("checkpoints").mkdir(exist_ok=True)
    rows = read("families_v3") + read("genres_v3")
    domains = sorted({r["domain"] for r in rows})
    reserved = set(random.Random(31415).sample(domains, 32))
    write("genre_test", (r for r in rows if r["domain"] in reserved))
    pool = [r for r in rows if r["domain"] not in reserved]
    write("pool", pool)
    train, val = split_indices([r["family_id"] for r in pool], 42, 0.1)
    assert len(val) > 2048 and len(val) % 8 == 0
    write("dev", (pool[i] for i in val[:1024]))
    write("cal", (pool[i] for i in val[1024:3072]))
    write("background", (pool[i] for i in train[:2048:8]))
    print(len(rows), len(train), len(val), sorted(reserved))
    write("legacy", (r for r in read("gated") if not r["heldout_phrasing_eval"]))
    model = Path(
        snapshot_download(
            "willalexm/instant-svm",
            revision="3249bd02aaee5ea191ef8eb30143daae408c2231",
            allow_patterns=["config.json", "model.safetensors"],
        )
    )
    torch.save(
        {
            "config": json.loads((model / "config.json").read_text()),
            "state_dict": load_file(model / "model.safetensors"),
        },
        "checkpoints/v2.pt",
    )


if __name__ == "__main__":
    prepare()
