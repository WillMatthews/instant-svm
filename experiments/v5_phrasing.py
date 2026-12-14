"""Supplemental rephrasing checks for the two exploratory checkpoints."""

import hashlib
import json
from pathlib import Path

from safetensors.torch import load_file

from experiments.v3_eval import index, predict, summarize
from experiments.v3_train import CK, embed, student
from experiments.v4_eval import load_tasks


def main():
    report = json.loads(Path("results/v5_eval.json").read_text())
    suites = {
        k: ts
        for k, ts in load_tasks(heldout=True, skip_genre=True).items()
        if k not in ("dev", "cal")
    }
    lookup = {}
    table = {k: index(ts, lookup) for k, ts in suites.items()}
    x = embed(list(lookup))
    net = student().eval()
    out = {}
    for name in ("v5_mix6400", "v5_rank3200"):
        path = CK / (name + ".safetensors")
        with path.open("rb") as f:
            assert (
                hashlib.file_digest(f, "sha256").hexdigest()
                == report["weights_sha256"][name]
            )
        net.load_state_dict(load_file(path, device="cuda"))
        out[name] = {}
        for k, ts in suites.items():
            out[name][k] = [
                summarize(predict(net, ts, table[k], x, x[:256], i))
                for i in range(min(len(t["descriptions"]) for t in ts))
            ]
            assert (
                abs(out[name][k][0]["auc"] - report["tests"][name][k]["auc"]) < 0.0001
            )
    Path("results/v5_phrasing.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
