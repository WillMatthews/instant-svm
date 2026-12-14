"""Paired diagnostic for the unfiltered teacher and a partial update."""
import json
from pathlib import Path

import numpy as np
import torch

from experiments.interpolation import interpolate
from instant_svm.bench import HypernetScorer, evaluate, load_ood40


def main():
    base = Path("checkpoints/v2.pt")
    scorer = HypernetScorer(base, "cuda")
    tasks = load_ood40()
    reports = {"v2": evaluate(scorer, tasks)}
    original = torch.load(base, map_location="cpu", weights_only=True)["state_dict"]
    for name, weight in [("baseline", 1.0), ("unfiltered", 1.0), ("unfiltered", 0.75)]:
        student = torch.load(f"checkpoints/e5_{name}.pt", map_location="cpu", weights_only=True)
        scorer.net.load_state_dict(interpolate(original, student["state_dict"], weight))
        reports[f"{name}_{weight}"] = evaluate(scorer, tasks)

    def auc(key):
        return np.array([row["auc"] for row in reports[key]["_per_task_canonical"]])

    rng = np.random.default_rng(42)
    pairs = rng.integers(len(tasks), size=(50000, len(tasks)))
    differences = {}
    for a, b in [("unfiltered_0.75", "v2"), ("baseline_1.0", "v2"),
                 ("unfiltered_1.0", "baseline_1.0")]:
        delta = auc(a) - auc(b)
        differences[f"{a} minus {b}"] = {
            "mean": float(delta.mean()),
            "ci95": np.quantile(delta[pairs].mean(axis=1), [0.025, 0.975]).tolist(),
            "improved": int((delta > 1e-10).sum()),
            "declined": int((delta < -1e-10).sum()),
            "by_group": dict(zip(["workplace", "genres", "tone", "logic"],
                                 delta.reshape(4, 10).mean(axis=1).tolist())),
        }
    Path("results/e5_paired.json").write_text(json.dumps(
        {"canonical_auc_differences": differences, "models": reports}, indent=2, allow_nan=False)+"\n")
    print(differences)


if __name__ == "__main__":
    main()
