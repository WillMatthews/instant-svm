"""Run v5 ranking, decision and probability experiments on the same frozen models.

OPENBLAS_NUM_THREADS=1 python -m experiments.v5_eval
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
from sklearn.model_selection import GroupKFold

from experiments.v3_calibrate import features, fit_predict, metrics
from experiments.v3_eval import index, paired, predict, read, summarize
from experiments.v3_train import CK, embed, rows, student
from experiments.v4_eval import load_tasks, provenance, row_metrics, validate
from instant_svm.calibration import fit_bias_shift
from instant_svm.probabilities import ProbabilityMap

EXTRA = Path("data/v5_cal.jsonl")
BASES = ("v2", "v5_mix0800", "v5_v3v40800")


def suites_for_run(skip_genre=False):
    suites = load_tasks(heldout=True, skip_genre=skip_genre)
    suites["dev3"] = read("dev")
    extra = rows(EXTRA)
    for t in extra:
        pos, neg, easy = (
            t["positives"],
            t["hard_negatives"],
            t.get("easy_negatives", []),
        )
        suites["cal"].append(
            {
                **t,
                "texts": pos + neg + easy,
                "labels": [1] * len(pos) + [0] * len(neg) + [2] * len(easy),
            }
        )
    if not extra:
        raise ValueError("Need v2 and v4 calibration rows")
    return suites


def offset(s, y):
    return fit_bias_shift(
        [a[b >= 0] for a, b in zip(s, y, strict=True)],
        [b[b >= 0] == 1 for b in y],
    )


def design(data, replace):
    """For replacement, remove b from every input and from the output margin."""
    bg = data["background"].astype(float)
    b = data["bias"]
    center = bg.mean(1) if replace else np.zeros_like(b)
    x = features(
        bg - center[:, None], data["weights"], np.zeros_like(b) if replace else b
    )
    return center, x


def fit_thresholds(cal, transfer):
    """Choose a policy on held-out families, then refit using all calibration rows.

    transfer contains only task weights, bias and fixed background scores.
    """
    s, y, groups = cal["scores"].astype(float), cal["labels"], cal["groups"]
    folds = min(5, len(np.unique(groups)))
    splits = list(GroupKFold(folds).split(s, groups=groups))
    midpoint = 0.5 * sum(
        np.nanmean(np.where(y == label, s, np.nan), axis=1) for label in (0, 1)
    )
    oof = {"unshifted": np.zeros(len(s)), "global": np.zeros(len(s))}
    shifts = {"unshifted": np.zeros(len(transfer["bias"]))}
    constants = {}
    for tr, va in splits:
        oof["global"][va] = offset(s[tr], y[tr])
    constants["global"] = float(np.median([oof["global"][va[0]] for _, va in splits]))
    shifts["global"] = np.full(len(transfer["bias"]), constants["global"])

    for name in ("learned", "replace"):
        center, x = design(cal, name == "replace")
        origin, z = design(transfer, name == "replace")
        target = center - midpoint
        aggressive = name + "_f1"
        oof[name], oof[aggressive] = np.zeros(len(s)), np.zeros(len(s))
        offsets = []
        for tr, va in splits:
            # Fit both ridge and its optional F1 offset exclusively on tr.
            pred = fit_predict(tuple(a[tr] for a in x), target[tr], x) - center
            offsets.append(offset(s[tr] + pred[tr, None], y[tr]))
            oof[name][va] = pred[va]
            oof[aggressive][va] = pred[va] + offsets[-1]
        shifts[name] = fit_predict(x, target, z) - origin
        constants[aggressive] = float(np.median(offsets))
        shifts[aggressive] = shifts[name] + constants[aggressive]

    scores = {name: metrics(cal, delta) for name, delta in oof.items()}
    best = max(scores, key=lambda key: scores[key]["f1"])
    selection = {
        "selected": best,
        "oof": scores,
        "folds": folds,
        "families": len(np.unique(groups)),
        "offsets": constants,
    }
    return selection, shifts, oof[best]


def calibrate(cal, tests):
    transfer = {
        k: np.concatenate([d[k] for d in tests.values()])
        for k in ("bias", "weights", "background")
    }
    selection, shifts, oof = fit_thresholds(cal, transfer)
    raw_map = ProbabilityMap.fit(cal["scores"], cal["labels"])
    shifted_map = ProbabilityMap.fit(cal["scores"] + oof[:, None], cal["labels"])
    report = {
        **selection,
        "platt": vars(raw_map),
        "adjusted_platt": vars(shifted_map),
        "thresholds": {},
        "probabilities": {},
    }
    start = 0
    results = {}
    for k, data in tests.items():
        s, y = data["scores"], data["labels"]
        sl = slice(start, start + len(s))
        start += len(s)
        report["thresholds"][k] = {
            name: metrics(data, a[sl]) for name, a in shifts.items()
        }
        adjusted = s + shifts[selection["selected"]][sl, None]
        report["probabilities"][k] = {
            "sigmoid": ProbabilityMap().metrics(s, y),
            "platt": raw_map.metrics(s, y),
            "adjusted_platt": shifted_map.metrics(adjusted, y),
        }
        results[k] = adjusted
    return report, results


def comparisons(names):
    pairs = [(m, b) for b in BASES if b in names for m in names if m != "v2" and m != b]
    for model, control in (("v5_rank", "v5_mix"), ("v5_mix", "v5_v3v4")):
        for m in names:
            baseline = control + m.removeprefix(model)
            if m.startswith(model) and baseline in names and (m, baseline) not in pairs:
                pairs.append((m, baseline))
    return pairs


def save_calibration(path, cal, background_vectors):
    arrays = {
        k: np.asarray(cal[k])
        for k in ("scores", "labels", "weights", "bias", "background")
    }
    arrays["background_vectors"] = np.asarray(background_vectors)
    arrays["groups"] = np.asarray(cal["groups"], dtype=str)
    if any(x.dtype.hasobject for x in arrays.values()):
        raise ValueError("Unsafe object array in calibration cache")
    np.savez(path, **arrays)


def evaluate(suites, models, load, score):
    counts = validate(suites)
    if {t["family_id"] for t in suites["dev3"]} & {
        t["family_id"] for k in suites if k != "dev3" for t in suites[k]
    }:
        raise ValueError("Overlapping v3 development families")
    names = ["v2", *models]
    dev = {}
    for name in names:
        load(name)
        v3, v4 = summarize(score("dev3")), summarize(score("dev"))
        dev[name] = {"v3": v3, "v4": v4, "auc": (v3["auc"] + v4["auc"]) / 2}
    eligible = [m for m in models if m.startswith(("v5_mix", "v5_rank"))]
    selected = max(eligible, key=lambda m: dev[m]["auc"])
    print("Selected", selected, dev[selected], flush=True)
    report = {
        "selected": selected,
        "eligible": eligible,
        "dev": dev,
        "suites": counts,
        "tests": {},
        "calibration": {},
        "adjusted": {},
        "paired": {},
        "phrasing": {},
        "calibration_note": "The 512 v2 calibration rules were held out of gradient updates, but originally used for v2 validation and checkpoint selection.",
        "genre_test_note": "Cross-set diagnostic. Genres may overlap v4 training.",
    }
    tests = [k for k in suites if k not in ("dev3", "dev", "cal")]
    values = {}
    for name in names:
        load(name)
        cal = score("cal")
        outputs = {k: score(k) for k in tests}
        raw = report["tests"][name] = {k: summarize(d) for k, d in outputs.items()}
        info, shifted = calibrate(cal, outputs)
        report["calibration"][name] = info
        adjusted = report["adjusted"][name] = {}
        values[name] = {}
        for k, d in outputs.items():
            raw[k].update(info["probabilities"][k]["sigmoid"])
            adjusted[k] = {
                "auc": raw[k]["auc"],
                **info["thresholds"][k][info["selected"]],
                **info["probabilities"][k]["adjusted_platt"],
            }
            values[name][k] = {
                **row_metrics(d),
                "adjusted_f1": row_metrics(
                    {"scores": shifted[k], "labels": d["labels"]}
                )["f1"],
            }
        del outputs, cal
        if name in (*BASES, selected):
            report["phrasing"][name] = {
                k: [summarize(score(k, i)) for i in range(1, counts[k]["descriptions"])]
                for k in tests
                if k != "genre_test"
            }
        print(
            name,
            info["selected"],
            {k: round(v["auc"], 4) for k, v in raw.items()},
            flush=True,
        )

    for model, base in comparisons(names):
        report["paired"][model + "-" + base] = {
            k: {
                metric: paired(
                    a,
                    values[base][k][metric],
                    np.array([t["family_id"] for t in suites[k]]),
                )
                for metric, a in values[model][k].items()
            }
            for k in tests
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/v5_eval.json"))
    parser.add_argument("--skip-genre", action="store_true")
    args = parser.parse_args()
    models = sorted(p.stem for p in CK.glob("v5_*.safetensors"))
    if not any(m.startswith(("v5_mix", "v5_rank")) for m in models):
        parser.error("No v5_mix or v5_rank checkpoints")
    manifest = provenance(models, Path("data/v4_dev.jsonl"))
    manifest["cal_sha256"] = hashlib.sha256(EXTRA.read_bytes()).hexdigest()
    for name, cfg in manifest["training"].items():
        if "cal" in cfg and cfg["cal"] != manifest["cal_sha256"]:
            raise ValueError(f"Calibration split mismatch for {name}")
    suites = suites_for_run(args.skip_genre)
    texts = {t["positives"][0]: i for i, t in enumerate(rows("data/background.jsonl"))}
    if list(texts.values()) != list(range(256)):
        raise ValueError("Expected 256 distinct v3 background examples")
    indexed = {k: index(t, texts) for k, t in suites.items()}
    print("Encoding", len(texts), "distinct texts", flush=True)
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
    load(report["selected"])
    save_calibration(CK / "v5_calibration.npz", score("cal"), vectors[:256])
    report["provenance"] = manifest
    report["weights_sha256"] = {}
    for name in models:
        with (CK / (name + ".safetensors")).open("rb") as f:
            report["weights_sha256"][name] = hashlib.file_digest(
                f, "sha256"
            ).hexdigest()
    report["selected_sha256"] = report["weights_sha256"][report["selected"]]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Wrote", args.out)


if __name__ == "__main__":
    main()
