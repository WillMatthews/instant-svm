"""Diagnostic for the three canonical OOD-40 negations.

Compare compiling the negative instruction directly with flipping the sign of
a manually matched positive rule. This assumes the task's stated domain (e.g.
customer messages) and does not infer the scope of negation automatically.

    python -m instant_svm.eval_negation --checkpoint checkpoints/v2.pt \
        --output results/negation_v2.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from instant_svm.bench import HypernetScorer, load_ood40
from instant_svm.calibration import summarize
from instant_svm.gpu import limit_gpu

AFFIRMATIVE = {
    "not_about_sports": "Detect when a piece of text is about sports",
    "customer_message_no_question": "Detect when a piece of text from a customer asks a question",
    "not_about_weather": "Detect when a piece of text is about the weather",
}


def evaluate(scorer):
    tasks = {t["name"]: t for t in load_ood40()}
    items = [(prompt, tasks[name]["texts"]) for name, positive in AFFIRMATIVE.items()
             for prompt in (tasks[name]["canonical"], positive)]
    scores = scorer.score(items)
    rows = {}
    for i, (name, positive) in enumerate(AFFIRMATIVE.items()):
        t = tasks[name]
        direct, flipped = scores[2 * i], -scores[2 * i + 1]
        rows[name] = {
            "prompt": t["canonical"],
            "affirmative": positive,
            "n_texts": len(direct),
            "decision_agreement": float(np.mean((direct > 0) == (flipped > 0))),
            "direct": summarize([t], [direct], 0),
            "flipped": summarize([t], [flipped], 0),
        }
    return rows


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    limit_gpu(args.device)
    results = {"checkpoint": str(args.checkpoint), "tasks": evaluate(HypernetScorer(args.checkpoint, args.device))}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(args.output.read_text())


if __name__ == "__main__":
    main()
