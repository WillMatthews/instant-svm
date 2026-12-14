"""Render the fixed comparisons in results/v3_eval.json as Markdown."""

import json
from pathlib import Path
from statistics import mean

SETS = {
    "genre_test": "Unseen genres",
    "challenge": "Challenge",
    "real": "Commons",
    "informal": "OpenAssistant",
    "ood40": "OOD-40",
    "ood5": "OOD-5",
}


def table(header, rows):
    def line(items):
        return (
            "| "
            + " | ".join(f"{x:.3f}" if isinstance(x, float) else str(x) for x in items)
            + " |"
        )

    print(line(header))
    print("|---|" + "---:|" * (len(header) - 1))
    for r in rows:
        print(line(r))
    print()


def main():
    r = json.loads(Path("results/v3_eval.json").read_text())
    tests = r["tests"]
    name = r["selected"]
    print("# V3 score tables\n")
    print(
        f"The development selection was **{name}**. See the [protocol and interpretation](v3-experiments.md) and [full results](../results/v3_eval.json).\n"
    )
    print("## Per-task ranking\n")
    print(
        "Entries are mean AUC. The cross-encoder requires each prompt and passage together at inference. The other rows compile a single linear classifier.\n"
    )
    table(
        ["Model", "Dev", *SETS.values()],
        [
            [m, r["dev"].get(m, {}).get("auc", "—"), *[scores[k]["auc"] for k in SETS]]
            for m, scores in tests.items()
        ],
    )
    print("## Paired ranking differences\n")
    print(
        "Positive values favour the first model. Intervals resample task families and use seed 42 for training. They exclude variation due to model selection and training seeds.\n"
    )
    for pair, d in r["paired"].items():
        print("### " + " versus ".join(pair.split("-")) + "\n")
        table(
            ["Evaluation", "Groups", "AUC difference", "95% low", "95% high"],
            [
                [title, d[k]["groups"], d[k]["delta"], *d[k]["ci95"]]
                for k, title in SETS.items()
            ],
        )
    print("## Training seed variation\n")
    print(
        "Each difference compares distillation against ordinary fine-tuning with the same seed. The data split and teacher are fixed.\n"
    )
    seedrows = []
    for k, title in SETS.items():
        changes = [
            tests["teacher" + i][k]["auc"] - tests["control" + i][k]["auc"]
            for i in ["", "17", "91"]
        ]
        seedrows.append([title, *changes, mean(changes)])
    table(["Evaluation", "Seed 42", "Seed 17", "Seed 91", "Mean"], seedrows)
    for m in ("v2", name):
        print(f"## {m}\n")
        print("### Canonical decisions and alternate wordings\n")
        table(
            [
                "Evaluation",
                "AUC",
                "F1",
                "Precision",
                "Recall",
                "Hard-negative accuracy",
                "Rephrased AUC",
                "Rephrased F1",
            ],
            [
                [
                    title,
                    *[
                        tests[m][k][metric]
                        for metric in ["auc", "f1", "precision", "recall", "hn_acc"]
                    ],
                    *[
                        mean(p[metric] for p in r["phrasing"][m][k])
                        if k in r["phrasing"][m]
                        else "—"
                        for metric in ["auc", "f1"]
                    ],
                ]
                for k, title in SETS.items()
            ],
        )
        cal = r["calibration"][m]
        print("### Threshold calibration\n")
        print(
            "The development-selected fraction is "
            + ", ".join(
                f"{cal['ood5']['development'][method]['fraction']:.3f} for {method}"
                for method in ("global", "learned")
            )
            + ". Shifting the intercept preserves AUC.\n"
        )
        table(
            [
                "Evaluation",
                "Original F1",
                "Global F1",
                "Learned F1",
                "Original HN",
                "Global HN",
                "Learned HN",
            ],
            [
                [
                    title,
                    *[
                        cal[k]["test"][method][metric]
                        for metric in ("f1", "hn_acc")
                        for method in ("unshifted", "global", "learned")
                    ],
                ]
                for k, title in SETS.items()
            ],
        )
        print("### Probability calibration\n")
        prob = r["probabilities"][m]["tests"]
        table(
            [
                "Evaluation",
                "Raw Brier",
                "Platt Brier",
                "Raw log loss",
                "Platt log loss",
                "Raw ECE",
                "Platt ECE",
            ],
            [
                [
                    title,
                    *[
                        prob[k][method][metric]
                        for metric in ("brier", "log_loss", "ece10")
                        for method in ("sigmoid", "platt")
                    ],
                ]
                for k, title in SETS.items()
            ],
        )
        print("### Known logical structure\n")
        print(
            "The composed version receives the component prompts and operator explicitly. It reverses the margin for an inverse and uses the minimum for conjunction or maximum for disjunction. Exclusion takes the minimum of one margin and the opposite of the other. Binary operations require two planes.\n"
        )
        table(
            ["Set and rule", "Direct AUC", "Composed AUC", "Direct F1", "Composed F1"],
            [
                [
                    f"{SETS[k]} {rule}",
                    *[
                        d[method][metric]
                        for metric in ("auc", "f1")
                        for method in ("direct", "composed")
                    ],
                ]
                for k in ("genre_test", "real")
                for rule, d in r["diagnostics"][m][k].items()
                if "direct" in d
            ],
        )
        print("### Storage precision of compiled weights\n")
        table(
            [
                "Evaluation",
                "Decisions",
                "FP16 flips",
                "Int8 flips",
                "FP16 AUC",
                "Int8 AUC",
            ],
            [
                [
                    title,
                    r["diagnostics"][m][k]["fp16"]["total"],
                    *[
                        r["diagnostics"][m][k][mode][metric]
                        for metric in ("decision_flips", "auc")
                        for mode in ("fp16", "int8")
                    ],
                ]
                for k, title in SETS.items()
            ],
        )
    print("## Breakdown by held-out genre\n")
    d = r["domains"]
    table(
        ["Genre", "Rules", "v2 AUC", "Candidate AUC", "v2 F1", "Candidate F1"],
        [
            [
                k,
                d[name][k]["n"],
                *[d[m][k][metric] for metric in ("auc", "f1") for m in ("v2", name)],
            ]
            for k in d[name]
        ],
    )


if __name__ == "__main__":
    main()
