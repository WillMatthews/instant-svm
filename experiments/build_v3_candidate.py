"""Verify the selected safetensors file and package a local demo checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from instant_svm.probabilities import ProbabilityMap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        choices=("candidate", "mixed", "long", "distilled", "v4", "v4_mix050"),
        default="candidate",
    )
    variant = parser.parse_args().variant
    version = "v4" if variant.startswith("v4") else "v3"
    report = json.loads(Path(f"results/{version}_eval.json").read_text())
    name = {
        "v4": report["selected"],
        "candidate": report["selected"],
        "distilled": "teacher",
    }.get(variant, variant)
    path = Path(f"checkpoints/v3_{variant}.safetensors")
    if version == "v4":
        path = Path(f"checkpoints/{name}.safetensors")
        with path.open("rb") as f:
            if (
                hashlib.file_digest(f, "sha256").hexdigest()
                != report["weights_sha256"][name]
            ):
                raise ValueError("Selected model checksum mismatch")
    elif variant == "candidate":
        with safe_open(path, framework="pt") as handle:
            if (handle.metadata() or {}).get("selected") != name:
                raise ValueError("Results and weights identify different candidates")
    elif not path.exists():
        path = Path(f"checkpoints/{name}.safetensors")
    state = load_file(path)
    base = torch.load("checkpoints/v2.pt", map_location="cpu", weights_only=True)
    ref = base["state_dict"]
    if state.keys() != ref.keys() or any(
        t.shape != ref[k].shape
        or t.dtype != ref[k].dtype
        or not torch.isfinite(t).all()
        for k, t in state.items()
    ):
        raise ValueError("Unexpected parameter names, shapes, precision or values")
    cfg = {
        k: v
        for k, v in base["config"].items()
        if k not in {"step", "val_metrics", "ood_metrics"}
    }
    cfg.update(candidate=name, val_metrics=report["dev"][name])
    if variant in ("candidate", "v4"):
        platt = (
            report["calibration"]["platt"]
            if variant == "v4"
            else report["probabilities"][name]
        )
        mapping = ProbabilityMap(platt["slope"], platt["intercept"])
        cfg["probability_map"] = vars(mapping)
    output = Path(f"checkpoints/v3_{variant}.pt")
    if variant == "v4":
        output = Path("checkpoints/v4_candidate.pt")
    elif variant == "v4_mix050":
        cfg.pop("probability_map", None)
        output = Path("checkpoints/v4_mix050.pt")
    torch.save({"config": cfg, "state_dict": state}, output)
    print(name, output)


if __name__ == "__main__":
    main()
