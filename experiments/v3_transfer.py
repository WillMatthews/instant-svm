"""Exploratory transfer of thresholds from v2 held-out prompts, after seeing the main results."""

import json
from pathlib import Path

from safetensors.torch import load_file

from experiments.v3_calibrate import evaluate, metrics
from experiments.v3_eval import CK, SETS, embed, index, predict, read, rows, student
from instant_svm.bench import load_heldout
from instant_svm.calibration import fit_bias_shift
from instant_svm.probabilities import ProbabilityMap


def main():
    tasks = {k: read(k) for k in SETS[2:]}
    tasks["fit"] = [
        {
            "family_id": "heldout" + str(i),
            "descriptions": [r["canonical"]],
            "texts": r["texts"],
            "labels": r["y"],
        }
        for i, r in enumerate(load_heldout())
    ]
    texts = {r["positives"][0]: i for i, r in enumerate(rows("data/background.jsonl"))}
    indexed = {k: index(v, texts) for k, v in tasks.items()}
    vectors = embed(list(texts))
    net = student().eval()
    report = {}
    for name in ["v2", "scratch", "mixed", "long", "teacher"]:
        if name != "v2":
            net.load_state_dict(load_file(CK / (name + ".safetensors")))
        fit = predict(net, tasks["fit"], indexed["fit"], vectors, vectors[:256])
        scores = fit["scores"]
        y = fit["labels"]
        offset = fit_bias_shift(
            [s[t >= 0] for s, t in zip(scores, y, strict=True)], [t[t >= 0] for t in y]
        )
        prob = ProbabilityMap.fit(scores, y)
        report[name] = {"offset": offset, "probability_map": vars(prob), "tests": {}}
        for k in SETS[2:]:
            test = predict(net, tasks[k], indexed[k], vectors, vectors[:256])
            res = evaluate(fit, test)
            report[name]["tests"][k] = {
                "f1_shift": metrics(test, offset),
                "learned": res["test"]["learned"],
                "learned_fraction": res["development"]["learned"]["fraction"],
                "unshifted": res["test"]["unshifted"],
                "platt": prob.metrics(test["scores"], test["labels"]),
            }
        print(name, offset, flush=True)
    Path("results/v3_transfer.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
