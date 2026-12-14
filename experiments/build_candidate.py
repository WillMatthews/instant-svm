"""Build a local single-pass pilot checkpoint without modifying the released weights."""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from experiments.interpolation import interpolate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("checkpoints/v2.pt"))
    parser.add_argument("--student", type=Path, default=Path("checkpoints/e5_unfiltered.pt"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/e5_blend75.pt"))
    args = parser.parse_args()
    base = torch.load(args.base, map_location="cpu", weights_only=True)
    if args.student.suffix == ".safetensors":
        state = load_file(args.student)
    else:
        state = torch.load(args.student, map_location="cpu", weights_only=True)["state_dict"]
    config = json.loads(Path("results/e5_unfiltered.json").read_text())["config"]
    if args.output.resolve() in {args.base.resolve(), args.student.resolve()}:
        parser.error("Choose a separate output file")
    weights = interpolate(base["state_dict"], state, .75)
    torch.save({"config": config, "state_dict": weights, "student_fraction": .75}, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
