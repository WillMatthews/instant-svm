"""Select on development AUC, then score frozen students, teacher and calibration."""

import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from scipy.stats import rankdata

from experiments.v3_calibrate import evaluate, metrics
from experiments.v3_diagnostics import compose, compressed
from experiments.v3_train import CK, embed, large_student, rows, student
from instant_svm.bench import load_ood5, load_ood40
from instant_svm.cross_encoder import CrossEncoderScorer
from instant_svm.probabilities import ProbabilityMap

MODELS = [
    "control",
    "quarter",
    "mixed",
    "scratch",
    "long",
    "control17",
    "control91",
    "teacher",
    "light",
    "soft",
    "filtered",
    "teacher17",
    "teacher91",
    "coverage",
    "coverage_teacher",
    "scratch_teacher",
]
SETS = ["dev", "cal", "genre_test", "ood5", "ood40", "challenge", "real", "informal"]


def read(name):
    if name in ("ood5", "ood40"):
        return [
            {
                "descriptions": [r["canonical"], *r["phrasings"].values()],
                "family_id": r["name"],
                "texts": r["texts"],
                "labels": np.where(r["y"] == 1, 1, np.where(r["hn"], 0, 2)),
            }
            for r in (load_ood5 if name == "ood5" else load_ood40)()
        ]
    path = (
        f"data/{name}.jsonl"
        if name in ("cal", "dev", "genre_test")
        else f"evals/v3_{name}.jsonl"
    )
    out = []
    for r in rows(path):
        a, b, c = r["positives"], r["hard_negatives"], r.get("easy_negatives", [])
        out.append(
            {
                **r,
                "texts": a + b + c,
                "labels": [1] * len(a) + [0] * len(b) + [2] * len(c),
            }
        )
    return out


def auc(scores, y):
    """Per-task Mann–Whitney AUC with half credit for ties and masked padding."""
    rank = rankdata(scores, axis=1, nan_policy="omit")
    n = (y == 1).sum(1)
    neg = ((y == 0) | (y == 2)).sum(1)
    return (np.where(y == 1, rank, 0.0).sum(1) - n * (n + 1) / 2) / (n * neg)


def summarize(data):
    values = auc(data["scores"], data["labels"])
    return {**metrics(data, 0.0), "auc": float(values.mean()), "n": len(values)}


def index(tasks, texts):
    width = max(len(r["texts"]) for r in tasks)
    labels = np.full((len(tasks), width), -1, dtype=np.int8)
    ids = np.zeros(labels.shape, dtype=int)
    for i, r in enumerate(tasks):
        n = len(r["texts"])
        ids[i, :n] = [texts.setdefault(s, len(texts)) for s in r["texts"]]
        labels[i, :n] = r["labels"]
    return ids, labels, np.array([r["family_id"] for r in tasks])


@torch.no_grad()
def predict(net, tasks, indexed, vectors, background, phrasing=0):
    ids, labels, groups = indexed
    desc = ["query: " + t["descriptions"][phrasing] for t in tasks]
    weights, bias = zip(
        *(
            net(**net.tokenize(desc[i : i + 256], "cuda", max_length=128))
            for i in range(0, len(desc), 256)
        )
    )
    w, b = torch.cat(weights).cpu().numpy(), torch.cat(bias).cpu().numpy()
    s = np.concatenate(
        [
            np.einsum("ij,ikj->ik", w[i : i + 512], vectors[ids[i : i + 512]])
            for i in range(0, len(w), 512)
        ]
    )
    return {
        "scores": np.where(labels >= 0, s + b[:, None], np.nan),
        "labels": labels,
        "groups": groups,
        "weights": w,
        "bias": b,
        "background": w @ background.T + b[:, None],
    }


def paired(a, b, groups):
    names, ind = np.unique(groups, return_inverse=True)
    diff = np.bincount(ind, weights=a - b) / np.bincount(ind)
    boot = np.random.default_rng(77).choice(diff, size=(10000, len(names))).mean(1)
    return {
        "groups": len(names),
        "delta": float(diff.mean()),
        "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
    }


def main():
    tasks = {name: read(name) for name in SETS}
    background = [r["positives"][0] for r in rows("data/background.jsonl")]
    texts = dict.fromkeys(background)
    texts = {s: i for i, s in enumerate(texts)}
    assert len(texts) == 256
    indexed = {k: index(t, texts) for k, t in tasks.items()}
    vectors = embed(list(texts))
    net = student().eval()
    original = {k: v.clone() for k, v in net.state_dict().items()}

    def load(name):
        if name == "v2":
            net.load_state_dict(original)
        else:
            raw = name.removesuffix("_blend")
            state = load_file(CK / (raw + ".safetensors"), device="cuda")
            if raw != name:
                for k, v in state.items():
                    if v.is_floating_point():
                        v.lerp_(original[k], 0.25)
            net.load_state_dict(state)

    def score(k, i=0):
        return predict(net, tasks[k], indexed[k], vectors, vectors[:256], i)

    # Only the primary seed is eligible for model selection.
    candidates = MODELS + ["teacher_blend", "control_blend", "long_blend"]
    dev = {}
    for name in ["v2", *candidates]:
        load(name)
        dev[name] = summarize(score("dev"))
    selected = max(
        (k for k in candidates if not k.endswith(("17", "91"))),
        key=lambda k: dev[k]["auc"],
    )
    print("Selected", selected, dev[selected], flush=True)

    load(selected)
    save_file(
        net.state_dict(),
        CK / "v3_candidate.safetensors",
        metadata={"selected": selected},
    )
    report = {
        "dev": dev,
        "selected": selected,
        "tests": {},
        "calibration": {},
        "paired": {},
        "phrasing": {},
    }
    all_auc = {}
    report["diagnostics"] = {}
    report["probabilities"] = {}
    report["domains"] = {}
    for name in ["v2", *candidates]:
        load(name)
        chosen = name in ("v2", selected)
        if chosen:
            cal = score("cal")
            platt = ProbabilityMap.fit(cal["scores"], cal["labels"])
            report["probabilities"][name] = {
                "slope": platt.slope,
                "intercept": platt.intercept,
                "tests": {},
            }
            report["diagnostics"][name] = {}
            report["calibration"][name] = {}
            report["phrasing"][name] = {}
        report["tests"][name] = {}
        all_auc[name] = {}
        for k in SETS[2:]:
            data = score(k)
            report["tests"][name][k] = summarize(data)
            all_auc[name][k] = auc(data["scores"], data["labels"])
            if chosen:
                diag = report["diagnostics"][name][k] = {}
                for mode in ("int8", "fp16"):
                    quant = compressed(data, vectors, indexed[k][0], mode)
                    valid = data["labels"] >= 0
                    diag[mode] = {
                        **summarize(quant),
                        "decision_flips": int(
                            (
                                (data["scores"][valid] > 0)
                                != (quant["scores"][valid] > 0)
                            ).sum()
                        ),
                        "total": int(valid.sum()),
                    }
                if k in ("genre_test", "real"):
                    for kind, direct, logic in compose(tasks[k], data):
                        diag[kind] = {
                            "direct": summarize(direct),
                            "composed": summarize(logic),
                        }
                if k == "genre_test":
                    domains = np.array([t["domain"] for t in tasks[k]])
                    report["domains"][name] = {
                        d: summarize(
                            {f: data[f][domains == d] for f in ("scores", "labels")}
                        )
                        for d in np.unique(domains)
                    }
                report["probabilities"][name]["tests"][k] = {
                    method: m.metrics(data["scores"], data["labels"])
                    for method, m in (("sigmoid", ProbabilityMap()), ("platt", platt))
                }
                info = evaluate(cal, data)
                info.pop("learned_shifts")
                report["calibration"][name][k] = info
                if k != "genre_test":
                    variants = [
                        summarize(score(k, i))
                        for i in range(1, min(len(t["descriptions"]) for t in tasks[k]))
                    ]
                    report["phrasing"][name][k] = variants
        print(
            name,
            {k: round(v["auc"], 4) for k, v in report["tests"][name].items()},
            flush=True,
        )
    for a, b in [
        (selected, "v2"),
        ("teacher", "control"),
        ("coverage_teacher", "coverage"),
        ("scratch_teacher", "scratch"),
    ]:
        report["paired"][a + "-" + b] = {
            k: paired(all_auc[a][k], all_auc[b][k], indexed[k][2]) for k in SETS[2:]
        }
    out = Path("results/v3_eval.json")
    out.write_text(json.dumps(report, indent=2, allow_nan=False))
    if (CK / "large.safetensors").exists():
        net = large_student().eval()
        net.load_state_dict(load_file(CK / "large.safetensors"))
        report["tests"]["large"] = {k: summarize(score(k)) for k in SETS[2:]}
        report["dev"]["large"] = summarize(score("dev"))
        out.write_text(json.dumps(report, indent=2, allow_nan=False))
    teacher = CrossEncoderScorer(CK / "teacher.pt", "cuda", 384)
    report["tests"]["cross"] = {}
    for k in SETS[2:]:
        s = teacher.score([(t["descriptions"][0], t["texts"]) for t in tasks[k]])
        labels = indexed[k][1]
        scores = np.full(labels.shape, np.nan)
        scores[labels >= 0] = np.concatenate(s)
        report["tests"]["cross"][k] = summarize({"scores": scores, "labels": labels})
        print("cross", k, report["tests"]["cross"][k], flush=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
