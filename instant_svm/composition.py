"""Instruction augmentation and same-text comparisons for hypernetwork training."""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from instant_svm.datasets_builder import PreEmbeddedTask


def training_records(records: list[dict]) -> list[dict]:
    """Keep the entire family of every held-out phrasing task out of training."""
    excluded = {r["family_id"] for r in records if r.get("heldout_phrasing_eval") and r.get("family_id") is not None}
    return [r for r in records if not r.get("heldout_phrasing_eval") and r.get("family_id") not in excluded]


def split_indices(family_ids: list[str | None], seed: int, val_fraction: float) -> tuple[list[int], list[int]]:
    """Split by family, preserving the v2 task shuffle when family IDs are absent."""
    groups = {}
    for i, family_id in enumerate(family_ids):
        key = ("row", i) if family_id is None else ("family", family_id)
        groups.setdefault(key, []).append(i)
    ordered = list(groups.values())
    random.Random(seed).shuffle(ordered)
    n = len(ordered)
    minimum = 5 if all(f is None for f in family_ids) else 2
    n_val = min(n - 1, max(1, int(n * val_fraction))) if n >= minimum and val_fraction > 0 else 0
    return ([i for group in ordered[n_val:] for i in group], [i for group in ordered[:n_val] for i in group])


def complement(description: str, rng: random.Random) -> str:
    """Negate the predicate, including for instructions about actions or style."""
    return rng.choice((
        'Match texts that fail this test: "{}"',
        'Keep only texts that do NOT satisfy the following rule: "{}"',
        'Invert the decision for this instruction: "{}"',
    )).format(description)


def disjunction(descriptions: list[str], rng: random.Random) -> str:
    """Keep the scope of each complete instruction explicit."""
    prefix = rng.choice(("Match at least one of these rules", "Accept if any of the following tests passes"))
    return prefix + ": " + " OR ".join(f'"{d}"' for d in descriptions)


def shared_examples(
    first: PreEmbeddedTask, second: PreEmbeddedTask, size: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stratify by both labels, so a rule change has visible effects even for rare exceptions."""
    cells = []
    for y1, a in enumerate((first.hard_neg_indices, first.pos_indices)):
        for y2, b in enumerate((second.hard_neg_indices, second.pos_indices)):
            indices = np.intersect1d(a, b, assume_unique=True)
            if indices.size:
                cells.append((indices, y1, y2))
    if size < len(cells) or any(len({c[j] for c in cells}) != 2 for j in (1, 2)):
        raise ValueError("Family pairs need both labels for each task on shared texts and room for every label pair")
    draws, first_y, second_y = [], [], []
    for i, (indices, y1, y2) in enumerate(cells):
        k = size // len(cells) + int(i < size % len(cells))
        draws.append(rng.choice(indices, size=k, replace=k > len(indices)))
        first_y.extend([y1] * k)
        second_y.extend([y2] * k)
    return np.concatenate(draws), np.asarray(first_y), np.asarray(second_y)


def consistency_loss(
    logits: torch.Tensor, pairs: list[tuple[int, int]], paraphrase_weight: float, complement_weight: float
) -> torch.Tensor:
    """Compare adjacent same-text rows. Signs +1/-1 denote paraphrases/complements."""
    rows, signs = torch.as_tensor(pairs, device=logits.device).unbind(dim=1)
    scores = logits.float()
    differences = scores[rows] - signs[:, None] * scores[rows + 1]
    weights = torch.where(signs == 1, paraphrase_weight, complement_weight)
    return (differences.square().mean(dim=1) * weights).mean()
