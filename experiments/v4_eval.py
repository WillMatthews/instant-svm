"""Select a v4 student on fixed development tasks, then assess frozen models on GPU.

OPENBLAS_NUM_THREADS=1 python -m experiments.v4_eval --heldout
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

from experiments.v3_calibrate import features, fit, metrics
from experiments.v3_eval import auc, index, paired, predict, read, summarize
from experiments.v3_train import CK, embed, rows, student
from instant_svm.bench import load_heldout
from instant_svm.probabilities import ProbabilityMap

CONTROLS = ("v4_legacy", "v4_specific", "v4_general", "v4_matched")


def load_tasks(heldout=False, skip_genre=False):
    dev = []
    for t in rows("data/v4_dev.jsonl"):
        a, b, c = t["positives"], t["hard_negatives"], t.get("easy_negatives", [])
        dev.append(
            {
                "family_id": t["family_id"],
                "descriptions": t["descriptions"],
                "texts": a + b + c,
                "labels": [1] * len(a) + [0] * len(b) + [2] * len(c),
            }
        )
    suites = {
        k: read(k) for k in ("cal", "ood5", "ood40", "real", "informal", "challenge")
    }
    if len(suites["cal"]) != 2048:
        raise ValueError("Expected the 2,048 calibration rules from v3_prepare")
    if not skip_genre:
        suites["genre_test"] = read("genre_test")
    if heldout:
        suites["heldout"] = [
            {
                "family_id": t["name"],
                "descriptions": [t["canonical"], *t["phrasings"].values()],
                "texts": t["texts"],
                "labels": t["y"],
            }
            for t in load_heldout()
        ]
    return {"dev": dev, **suites}


def validate(suites):
    groups = {k: {r["family_id"] for r in rows} for k, rows in suites.items()}
    for source in ("dev", "cal"):
        for name in suites:
            if name != source and groups[source] & groups[name]:
                raise ValueError(f"Overlapping {source} and {name} families")
    return {
        k: {
            "tasks": len(ts),
            "families": len(groups[k]),
            "descriptions": min(len(t["descriptions"]) for t in ts),
        }
        for k, ts in suites.items()
    }


def provenance(models, dev_path):
    """Reject stale sweep checkpoints if their training manifest names a different split."""
    digest = hashlib.sha256(dev_path.read_bytes()).hexdigest()
    manifests = {}
    for name in models:
        path = CK / (name + ".json")
        if path.exists():
            meta = json.loads(path.read_text())
            if meta.get("dev", digest) != digest:
                raise ValueError(f"Development split mismatch for {name}")
            manifests[name] = meta
    return {"dev_sha256": digest, "training": manifests}


def row_metrics(data):
    s, y = data["scores"], data["labels"]
    pred = s > 0
    tp = (pred & (y == 1)).sum(1)
    return {"auc": auc(s, y), "f1": 2 * tp / (pred.sum(1) + (y == 1).sum(1))}


def calibration(cal, tests):
    """Fit both procedures once. Use only background and classifier features for transfer."""
    platt = ProbabilityMap.fit(cal["scores"], cal["labels"])
    x = features(
        *(
            np.concatenate([d[k] for d in tests.values()])
            for k in ("background", "weights", "bias")
        )
    )
    shifts, _, selection = fit(cal, x)
    report = {
        "platt": {"slope": platt.slope, "intercept": platt.intercept},
        "threshold_selection": selection,
        "global_shift": shifts["global"],
        "probabilities": {},
        "thresholds": {},
    }
    start = 0
    for k, data in tests.items():
        s, y = data["scores"], data["labels"]
        report["probabilities"][k] = {
            name: mapping.metrics(s, y)
            for name, mapping in (("sigmoid", ProbabilityMap()), ("platt", platt))
        }
        local = shifts["learned"][start : start + len(y)]
        start += len(y)
        report["thresholds"][k] = {
            name: {
                **metrics(data, b),
                "mean_shift": float(np.mean(b)),
                "std_shift": float(np.std(b)),
            }
            for name, b in (
                ("unshifted", 0.0),
                ("global", shifts["global"]),
                ("learned", local),
            )
        }
    return report


def evaluate(suites, models, load, score):
    """The model loader and scoring callback can be replaced by CPU fixtures."""
    counts = validate(suites)
    names = ["v2", *models]
    dev = {}
    for name in names:
        load(name)
        dev[name] = summarize(score("dev"))
    selected = max(
        (m for m in models if m not in CONTROLS), key=lambda m: dev[m]["auc"]
    )
    print("Selected", selected, dev[selected], flush=True)
    report = {
        "suites": counts,
        "dev": dev,
        "selected": selected,
        "tests": {},
        "phrasing": {},
        "paired": {},
    }
    if "genre_test" in suites:
        report["genre_test_note"] = (
            "Cross-set diagnostic. Genres may overlap v4 training."
        )
    values = {}
    tests = [k for k in suites if k not in ("dev", "cal")]
    for name in names:
        load(name)
        outputs = {k: score(k) for k in tests}
        report["tests"][name] = {k: summarize(d) for k, d in outputs.items()}
        values[name] = {k: row_metrics(d) for k, d in outputs.items()}
        if name == selected:
            report["calibration"] = calibration(score("cal"), outputs)
        del outputs
        if name in ("v2", "v4_mix000", selected):
            report["phrasing"][name] = {
                k: [summarize(score(k, i)) for i in range(1, counts[k]["descriptions"])]
                for k in tests
                if k != "genre_test"
            }
        print(
            name,
            {k: round(v["auc"], 4) for k, v in report["tests"][name].items()},
            flush=True,
        )

    for base in ("v2", "v4_mix000", "v4_legacy", "v4_specific", "v4_mix100"):
        if base not in names:
            continue
        for model in models:
            if model != base:
                report["paired"][model + "-" + base] = {
                    k: {
                        metric: paired(
                            values[model][k][metric],
                            values[base][k][metric],
                            np.array([t["family_id"] for t in suites[k]]),
                        )
                        for metric in ("auc", "f1")
                    }
                    for k in tests
                }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models", nargs="+", help="Candidate checkpoint stems under checkpoints/"
    )
    parser.add_argument(
        "--heldout", action="store_true", help="Include the 200 v2 phrasing tasks"
    )
    parser.add_argument(
        "--skip-genre", action="store_true", help="Skip the v3 cross-set diagnostic"
    )
    parser.add_argument("--out", type=Path, default=Path("results/v4_eval.json"))
    args = parser.parse_args()
    models = args.models or sorted(
        p.stem
        for prefix in ("v4_mix", "v4_size")
        for p in CK.glob(prefix + "*.safetensors")
        if p.stem.removeprefix(prefix).isdigit()
    )
    if args.models is None:
        models.extend(
            name for name in CONTROLS if (CK / (name + ".safetensors")).exists()
        )
    if (
        not set(models).difference(CONTROLS)
        or "v2" in models
        or len(set(models)) != len(models)
    ):
        parser.error("Provide distinct v4 candidates. v2 is included automatically.")
    for name in models:
        path = CK / (name + ".safetensors")
        if not path.is_file():
            parser.error(f"Missing {path}")

    manifest = provenance(models, Path("data/v4_dev.jsonl"))
    suites = load_tasks(args.heldout, args.skip_genre)
    texts = {t["positives"][0]: i for i, t in enumerate(rows("data/background.jsonl"))}
    if len(texts) != 256 or list(texts.values()) != list(range(256)):
        raise ValueError("Expected the 256 distinct training passages from v3_prepare")
    indexed = {k: index(tasks, texts) for k, tasks in suites.items()}
    print("Encoding", len(texts), "distinct passages", flush=True)
    vectors = embed(list(texts))
    net = student().eval()
    original = {k: v.clone() for k, v in net.state_dict().items()}

    def load(name):
        net.load_state_dict(
            original
            if name == "v2"
            else load_file(CK / (name + ".safetensors"), device="cuda")
        )

    def score(k, i=0):
        return predict(net, suites[k], indexed[k], vectors, vectors[:256], i)

    report = evaluate(suites, models, load, score)
    report["provenance"] = manifest
    report["weights_sha256"] = {}
    for name in models:
        with (CK / (name + ".safetensors")).open("rb") as f:
            report["weights_sha256"][name] = hashlib.file_digest(
                f, "sha256"
            ).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Wrote", args.out)


if __name__ == "__main__":
    main()
