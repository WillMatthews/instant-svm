"""Generate the v5 comparisons directly from the saved evaluation."""

import json
from pathlib import Path

from tabulate import tabulate

SUITES = {
    "ood40": "OOD-40",
    "ood5": "OOD-5",
    "real": "Commons",
    "informal": "OpenAssistant",
    "challenge": "Challenge",
    "heldout": "V2 held out",
    "genre_test": "V3 genres",
}
STEPS = (800, 1600, 3200, 6400)


def title(model):
    if model == "v2":
        return "Released v2"
    return {"v5_rank": "Pairwise", "v5_mix": "Three-way", "v5_v3v4": "V3/V4"}[
        model[:-4]
    ] + f" {int(model[-4:]):,}"


def render(report):
    selected = report["selected"]
    models = [
        "v2",
        *[f"v5_{mode}{step:04d}" for mode in ("v3v4", "mix", "rank") for step in STEPS],
    ]
    pages = [
        "# V5 score tables",
        f"The selected model was **{title(selected)}**. See [experimental design](v5.md) and [raw results](../results/v5_eval.json). Scores use the canonical instruction unless indicated. V3 genres are a diagnostic because training data can share genre labels.",
    ]

    def table(headers, rows):
        pages.append(tabulate(rows, headers, tablefmt="github", floatfmt=".4f"))

    pages.extend(
        [
            "## Ranking",
            "Each task gets equal weight within its suite. Selection uses the unweighted mean of the two development AUCs. Released v2 and V3/V4 controls are ineligible.",
        ]
    )
    table(
        ["Run", "V3 dev", "V4 dev", "Dev mean", *SUITES.values()],
        [
            [
                title(m),
                report["dev"][m]["v3"]["auc"],
                report["dev"][m]["v4"]["auc"],
                report["dev"][m]["auc"],
                *[report["tests"][m][s]["auc"] for s in SUITES],
            ]
            for m in models
        ],
    )
    pages.append("## Ranking with alternative wording")
    keys = [s for s in SUITES if s != "genre_test"]
    table(
        ["Run", *[SUITES[s] for s in keys]],
        [
            [title(m), *[sum(row["auc"] for row in d[s]) / len(d[s]) for s in keys]]
            for m, d in report["phrasing"].items()
        ],
    )
    for metric, label in [("f1", "F1"), ("hn_acc", "Hard-negative accuracy")]:
        for part, subtitle in [
            ("tests", "original boundary"),
            ("adjusted", "calibration-selected boundary"),
        ]:
            pages.append(f"## {label} with the {subtitle}")
            table(
                ["Run", *[SUITES[s] for s in keys]],
                [
                    [title(m), *[report[part][m][s][metric] for s in keys]]
                    for m in models
                ],
            )
    pages.extend(
        [
            "## Decision rules",
            "Mean F1 on calibration folds, grouped by family. The highest value in each row determines that model's operating point.",
        ]
    )
    policies = list(report["calibration"][selected]["oof"])
    table(
        ["Run", "Selected", *policies],
        [
            [
                title(m),
                report["calibration"][m]["selected"],
                *[report["calibration"][m]["oof"][p]["f1"] for p in policies],
            ]
            for m in models
        ],
    )
    pages.extend(
        [
            "## Probability calibration for the development winner",
            "Lower is better. Platt uses original scores. Adjusted Platt uses the selected boundary and a separate fit on out-of-fold scores.",
        ]
    )
    probs = report["calibration"][selected]["probabilities"]
    table(
        ["Suite", "Mapping", "Brier", "Log loss", "ECE"],
        [
            [label, p, v["brier"], v["log_loss"], v["ece10"]]
            for s, label in SUITES.items()
            for p, v in probs[s].items()
        ],
    )
    pages.extend(
        [
            "## Paired changes in AUC",
            "Each cell gives the first model minus the second and a 95% paired bootstrap interval. Resampling uses whole task groups. These intervals do not account for seed variability or multiple comparisons.",
        ]
    )

    def interval(d):
        a, b = d["ci95"]
        return f"{d['delta']:+.4f} [{a:+.4f}, {b:+.4f}]"

    pairs = [(selected, "v2")] + [
        (f"v5_{a}{n:04d}", f"v5_{b}{n:04d}")
        for a, b in (("mix", "v3v4"), ("rank", "mix"))
        for n in STEPS
    ]
    table(
        ["Comparison", "OOD-40", "Commons", "OpenAssistant", "Challenge"],
        [
            [
                f"{title(a)} vs {title(b)}",
                *[
                    interval(report["paired"][a + "-" + b][s]["auc"])
                    for s in ("ood40", "real", "informal", "challenge")
                ],
            ]
            for a, b in pairs
        ],
    )
    return "\n\n".join(pages) + "\n"


if __name__ == "__main__":
    Path("docs/v5-tables.md").write_text(
        render(json.loads(Path("results/v5_eval.json").read_text()))
    )
