"""Test partial updates to v2. Run with python -m experiments.interpolation."""
import argparse
import json
from pathlib import Path

import torch

from instant_svm.bench import HypernetScorer, _task, load_ood5, load_ood40
from instant_svm.calibration import experiment
from instant_svm.datasets_builder import synthetic_splits
from instant_svm.gpu import limit_gpu


def interpolate(base, target, fraction):
    if base.keys() != target.keys() or not 0 <= fraction <= 1:
        raise ValueError("Expected compatible state dictionaries and fraction in [0,1]")
    return {
        key: torch.lerp(t, target[key], fraction) if t.is_floating_point() else t
        for key, t in base.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("checkpoints/v2.pt"))
    parser.add_argument("--students", type=Path, nargs="+", required=True)
    parser.add_argument("--jsonl", type=Path, default=Path("data/e5_pilot.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("results/e5_interpolation.json"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    limit_gpu(args.device)
    _, val = synthetic_splits(args.jsonl, seed=42)
    dev = [_task(t["idea"], t["descriptions"][0], {}, t["positives"], t["hard_negatives"]) for t in val]
    tests = {"ood5": load_ood5(), "ood40": load_ood40()}
    scorer = HypernetScorer(args.base, args.device)
    original = torch.load(args.base, map_location="cpu", weights_only=True)["state_dict"]
    reports = {}
    for student in args.students:
        checkpoint = torch.load(student, map_location="cpu", weights_only=True)
        if checkpoint["config"]["training"]["seed"] != 42:
            raise ValueError("Use seed 42 for these runs")
        for fraction in [0., .25, .5, .75, 1.]:
            key = f"{student.stem}_{fraction}" if fraction else "v2"
            if key in reports:
                continue
            scorer.net.load_state_dict(interpolate(original, checkpoint["state_dict"], fraction))
            report = experiment(scorer, dev, tests)
            reports[key] = report
            print(key, report["test"]["ood40"], flush=True)
            args.output.write_text(json.dumps(reports, indent=2) + "\n")
        del checkpoint


if __name__ == "__main__":
    main()
