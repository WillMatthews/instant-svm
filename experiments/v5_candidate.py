"""Package the development winner and reproduce its learned operating point locally."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from experiments.v5_eval import design
from instant_svm.bench import HypernetScorer, load_ood_v3
from instant_svm.calibration import shift_bias
from instant_svm.probabilities import ProbabilityMap

CK = Path("checkpoints")
MODEL = CK / "v5_candidate.pt"
POLICY = CK / "v5_threshold.npz"


def fit_policy(data, info):
    """Store plain arrays for the final full-calibration fit, never test scores."""
    name = info["selected"]
    rule = {"offset": info["offsets"].get(name, 0.0), "method": name}
    if name in ("unshifted", "global"):
        return rule
    center, (stats, direction) = design(data, name.startswith("replace"))
    s, y = data["scores"].astype(float), data["labels"]
    target = center - 0.5 * sum(
        np.nanmean(np.where(y == lab, s, np.nan), axis=1) for lab in (0, 1)
    )
    scale = StandardScaler().fit(stats)
    x = np.column_stack(
        (scale.transform(stats).clip(-4, 4), direction * np.sqrt(stats.shape[1]))
    )
    reg = Ridge(alpha=0.1 * len(target)).fit(x, target)
    return {
        **rule,
        "bg": data["background_vectors"],
        "mean": scale.mean_,
        "scale": scale.scale_,
        "coef": reg.coef_,
        "ridge_intercept": reg.intercept_,
        "clip": np.quantile(target, [0.025, 0.975]),
    }


def shifts(policy, weights, bias):
    name = str(policy["method"])
    if name in ("unshifted", "global"):
        return np.full(len(weights), policy["offset"], dtype=float)
    data = {
        "weights": weights,
        "bias": bias,
        "background": weights @ policy["bg"].T + bias[:, None],
    }
    origin, (stats, direction) = design(data, name.startswith("replace"))
    x = np.column_stack(
        (
            ((stats - policy["mean"]) / policy["scale"]).clip(-4, 4),
            direction * np.sqrt(stats.shape[1]),
        )
    )
    return (
        np.clip(x @ policy["coef"] + policy["ridge_intercept"], *policy["clip"])
        - origin
        + policy["offset"]
    )


def destinations(variant):
    if variant is None:
        return MODEL, POLICY
    if variant not in ("v5_rank3200", "v5_mix6400"):
        raise ValueError("Unknown variant")
    return CK / (variant + ".pt"), CK / (variant + "_threshold.npz")


def package(variant=None):
    model_path, policy_path = destinations(variant)
    report = json.loads(Path("results/v5_eval.json").read_text())
    name = variant or report["selected"]
    if name not in report["dev"] or Path(name).name != name:
        raise ValueError("Invalid checkpoint name")
    path = CK / (name + ".safetensors")
    with path.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != report["weights_sha256"][name]
        ):
            raise ValueError("Weights differ from the selected model")
    state = load_file(path)
    base = torch.load(CK / "v2.pt", map_location="cpu", weights_only=True)
    ref = base["state_dict"]
    if state.keys() != ref.keys() or any(
        t.shape != ref[k].shape
        or t.dtype != ref[k].dtype
        or not torch.isfinite(t).all()
        for k, t in state.items()
    ):
        raise ValueError("Incompatible model state")
    cfg = {
        k: v
        for k, v in base["config"].items()
        if k not in ("val_metrics", "ood_metrics", "step", "probability_map")
    }
    info = report["calibration"][name]
    cfg.update(
        candidate=name, val_metrics=report["dev"][name], probability_map=info["platt"]
    )
    if info["selected"] in ("global", "unshifted"):
        policy = fit_policy({}, info)
    else:
        with np.load(
            CK / ((variant or "v5") + "_calibration.npz"), allow_pickle=False
        ) as cal:
            policy = fit_policy(dict(cal), info)
    mapping = ProbabilityMap(**info["adjusted_platt"])
    np.savez(policy_path, **policy, **vars(mapping), candidate=name)
    torch.save({"config": cfg, "state_dict": state}, model_path)
    print(name, info["selected"], model_path, policy_path, flush=True)


class AdjustedScorer(HypernetScorer):
    """Apply the separately fitted offset to each compiled classifier once."""

    def __init__(self, device="cpu", variant=None):
        model_path, policy_path = destinations(variant)
        super().__init__(model_path, device)
        with np.load(policy_path, allow_pickle=False) as f:
            self.policy = dict(f)
        if self.cfg["candidate"] != str(self.policy["candidate"]):
            raise ValueError("Calibration and weights differ")
        self.probability_map = ProbabilityMap(
            float(self.policy["slope"]), float(self.policy["intercept"])
        )

    def generate(self, descs):
        svms = super().generate(descs)
        if not svms:
            return []
        delta = shifts(
            self.policy, np.stack([s.w for s in svms]), np.array([s.b for s in svms])
        )
        return [shift_bias(s, float(d)) for s, d in zip(svms, delta, strict=True)]


def replay(variant=None):
    from experiments.v3_eval import summarize

    scorer = AdjustedScorer(variant=variant)
    out = {}
    for key, tasks in load_ood_v3().items():
        scores = scorer.score([(t["canonical"], t["texts"]) for t in tasks])
        width = max(map(len, scores))
        s = np.full((len(tasks), width), np.nan)
        y = np.full(s.shape, -1)
        for i, (row, task) in enumerate(zip(scores, tasks, strict=True)):
            s[i, : len(row)] = row
            y[i, : len(row)] = np.where(task["y"] == 1, 1, np.where(task["hn"], 0, 2))
        out[key] = {
            **summarize({"scores": s, "labels": y}),
            **scorer.probability_map.metrics(s, y),
        }
        print(key, out[key], flush=True)
    (Path("results") / ((variant or "v5") + "_cpu.json")).write_text(
        json.dumps(out, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-replay", action="store_true")
    parser.add_argument("--variant", choices=["v5_mix6400", "v5_rank3200"])
    args = parser.parse_args()
    package(args.variant)
    if args.cpu_replay:
        replay(args.variant)
