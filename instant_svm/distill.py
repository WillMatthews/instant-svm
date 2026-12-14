"""Cache cross-encoder margins for synthetic training tasks.

python -m instant_svm.distill --jsonl data/tasks.jsonl --checkpoint checkpoints/cross.pt \
    --output checkpoints/teacher.npz --seed 42

Score each task's canonical prompt once. The student can see any equivalent
paraphrase. Public tasks, generated compositions and unscored background
examples retain their supervised loss but contribute no teacher gradient.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch


def margin_loss(logits: torch.Tensor, labels: torch.Tensor, targets: torch.Tensor,
                filtered: bool = False) -> torch.Tensor:
    """Mean squared error of positive-minus-negative score gaps.

    NaN targets mark missing teacher scores. Each covered task has equal weight,
    even when it has few hard negatives. The average is zero for empty batches.
    """
    scored = torch.isfinite(targets)
    teacher = torch.where(scored, targets, 0.0)
    pairs = (scored & (labels > 0.5)).unsqueeze(2) & (scored & (labels <= 0.5)).unsqueeze(1)
    if filtered:
        pairs &= teacher.unsqueeze(2) > teacher.unsqueeze(1)
    delta = logits.float() - teacher
    errors = (delta.unsqueeze(2) - delta.unsqueeze(1)).square()
    count = pairs.sum((1, 2))
    task_loss = (errors * pairs).sum((1, 2)) / count.clamp_min(1)
    return task_loss.sum() / (count > 0).sum().clamp_min(1)


def _digest(jsonl: Path) -> str:
    with Path(jsonl).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_cache(jsonl: Path, tasks: list[dict], scorer, output: Path) -> None:
    """Use the embedding loader's positive then hard-negative ordering for every task."""
    scores = []
    digest = _digest(jsonl)
    for i in range(0, len(tasks), 1024):
        chunk = tasks[i:i + 1024]
        items = [(t["descriptions"][0], t["positives"] + t["hard_negatives"]) for t in chunk]
        for (_, texts), values in zip(items, scorer.score(items), strict=True):
            if np.shape(values) != (len(texts),) or not np.isfinite(values).all():
                raise ValueError("Expected a finite cross-encoder score for each training text")
            scores.append(values)
        if len(scores) % 1024 == 0:
            print(f"Scored {len(scores)} / {len(tasks)} tasks", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("wb") as f:
        np.savez(f, sha256=digest, task_ids=[t["task_id"] for t in tasks],
                 offsets=np.cumsum([0] + list(map(len, scores))), scores=np.concatenate(scores).astype(np.float32))
    temporary.replace(output)


class CrossTeacher:
    def __init__(self, by_task: dict[str, dict[int, float]]):
        self.by_task = by_task

    @classmethod
    def from_jsonl(cls, path: Path, bundle, cache_path: Path) -> CrossTeacher:
        """Bind teacher scores to actual batch IDs, including merged public/synthetic offsets."""
        with np.load(cache_path, allow_pickle=False) as cache:
            if cache["sha256"].item() != _digest(path):
                raise ValueError("Teacher cache was built for a different JSONL. Rebuild the cache.")
            offsets, scores = cache["offsets"], cache["scores"]
            task_ids = cache["task_ids"].tolist()
        train = {t.task_id: t for t in bundle.train_tasks if t.source == "synthetic"}
        if not train or set(task_ids) != set(train):
            raise ValueError("Teacher and student need identical training splits. Check --seed.")
        by_task = {}
        for i, task_id in enumerate(task_ids):
            task = train[task_id]
            indices = np.concatenate([task.pos_indices, task.hard_neg_indices])
            values = scores[offsets[i]:offsets[i + 1]]
            by_task[task_id] = dict(zip(indices.tolist(), values, strict=True))
        return cls(by_task)

    def loss(self, logits, labels, rows, filtered: bool = False) -> torch.Tensor:
        if len(rows) != len(logits):
            raise ValueError("Need one teacher row per sampled task")
        targets = np.full(tuple(logits.shape), np.nan, dtype=np.float32)
        for i, (task, ids) in enumerate(rows):
            if task is not None and task.task_id in self.by_task:
                lookup = self.by_task[task.task_id]
                targets[i] = [lookup.get(j, np.nan) for j in ids.tolist()]
        return margin_loss(logits, labels, torch.as_tensor(targets, device=logits.device), filtered)


def main():
    from instant_svm.cross_encoder import CrossEncoderScorer
    from instant_svm.datasets_builder import synthetic_splits
    from instant_svm.gpu import limit_gpu

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jsonl", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    limit_gpu(args.device)
    tasks, _ = synthetic_splits(args.jsonl, args.seed)
    scorer = CrossEncoderScorer(args.checkpoint, args.device, args.batch)
    if scorer.seed is not None and scorer.seed != args.seed:
        ap.error("Match --seed to the teacher checkpoint to protect validation tasks")
    save_cache(args.jsonl, tasks, scorer, args.output)
    print(f"Saved scores for {len(tasks)} training tasks to {args.output}")


if __name__ == "__main__":
    main()
