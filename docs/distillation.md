# Cross-encoder distillation

The [cross-encoder](../instant_svm/cross_encoder.py) reads a rule and a text together. A student in [train.py](../instant_svm/train.py) can learn its relative preferences while still producing one linear classifier. Teacher inference happens offline. A deployed student needs only its usual prompt encoder and frozen text embeddings.

## What the student learns

For a positive $x^+$ and a labelled negative $x^-$ of the same rule, compare the score gaps from the student $s$ and teacher $t$.

$$
L_{pair} = \left[(s(x^+)-s(x^-))-(t(x^+)-t(x^-))\right]^2
$$

[Margin-MSE](https://arxiv.org/abs/2010.02666) originally transferred ranking information between retrieval architectures. Here the teacher scores the canonical wording of each task. The student may see a paraphrase during training. [The loss](../instant_svm/distill.py) averages over all available positive–negative pairs per sampled task, then averages the tasks with at least one covered pair. Unscored background examples, generated prompts without an associated labelled task, and public tasks still receive ordinary supervised training.

The optional `--teacher-filter` keeps pairs only when the teacher ranks the positive strictly higher. This removes contradictory gradients on reversed pairs, though the surviving score gaps can still be misleading. Check teacher quality before interpreting the student results. A weak teacher can pull even correctly ranked students toward gaps that are too small.

A shared shift of all student scores leaves this objective unchanged. In particular, on one plane the teacher supplies no gradient for the intercept. Keep the supervised classification loss active and assess F1 at zero separately from AUC. The existing `--distill-weight` controls cosine alignment with supervised SVM normals. It is independent of `--teacher-weight`, which scales the cross-encoder loss.

## What the tiny teacher learned

On the [pilot training rules](../results/tiny_teacher_pairs.json), the teacher ranked the positive above the negative in **85,590 of 145,152 pairs (59.0%)**. These counts exhaust all labelled positive–negative combinations for the canonical prompts. They describe the supervision available before minibatch sampling, with more weight for rules that have more pairs.

| Rule | Correctly ordered pairs |
|---|---:|
| A / B | 78.1% / 77.6% |
| NOT A / NOT B | 22.3% / 23.2% |
| Both / either | 82.4% / 90.0% |
| A only / B only | 55.4% / 54.2% |

The teacher frequently reversed the two complements even on its own training examples. Filtering removes those reversed pairs, so a complement prompt receives fewer distinct teaching examples. A task with one surviving pair gets as much weight as a task with many. These figures are specific to the small CPU teacher.

## Did those preferences transfer?

In the [matched evaluation](../results/tiny_teacher_families.json), the teacher led on canonical OOD-40 AUC but trailed every student on held-out family AUC. The complement column measures the fraction of examples classified correctly under both a rule and its exact opposite on those families.

| Model | Family AUC | Complement | OOD-40 AUC | OOD-40 F1 at zero | OOD-40 hard-negative accuracy |
|---|---:|---:|---:|---:|---:|
| Cross-encoder teacher | 0.593 | 0.042 | 0.7241 | 0.532 | 0.645 |
| [Student baseline](../results/tiny_baseline.json) | 0.672 | 0.328 | 0.6855 | 0.557 | 0.536 |
| [All teacher pairs](../results/tiny_unfiltered.json) | 0.660 | 0.275 | 0.6864 | 0.582 | 0.513 |
| [Correctly ordered pairs](../results/tiny_filtered.json) | 0.661 | 0.285 | 0.6859 | 0.579 | 0.514 |

**Student OOD-40 AUC moved by less than 0.001.** F1 at zero rose by about two percentage points while hard-negative accuracy fell by a similar amount. Both students lost ground on the family validation set, especially on complements. The teacher changed its decision for only 8.9% of the exact complement examples. Filtering by individual pair order left most of the decline in place. These single-seed results support keeping teacher supervision optional and testing teachers that respond to the rule change itself.

## Reproduce the small CPU experiment

Use the same [pre-audit pilot file](composition-pilot.md) for every command. Its 160 families contain eight rules each. The seed-42 split reserves 16 complete families for validation, including checkpoint selection. These results measure behaviour on a small development set and on independent OOD suites. The pilot uses a 128-dimensional encoder, so compare students against the matched pilot baseline.

The pilot used [prajjwal1/bert-tiny](https://huggingface.co/prajjwal1/bert-tiny) in `checkpoints/tiny`. Its original configuration lacks a model type. The following preparation sets it to BERT and saves the tokenizer for Transformers 5.

```bash
python - <<'PY'
import json
from pathlib import Path
from huggingface_hub import snapshot_download
from transformers import BertTokenizer

path = Path("checkpoints/tiny")
snapshot_download("prajjwal1/bert-tiny", local_dir=path,
                  allow_patterns=["config.json", "pytorch_model.bin", "vocab.txt"])
config = path / "config.json"
config.write_text(json.dumps({**json.loads(config.read_text()), "model_type": "bert"}))
BertTokenizer(vocab=str(path / "vocab.txt"), do_lower_case=True).save_pretrained(path)
PY
```

Train the teacher and cache its raw scores on training tasks only. Keep the JSONL unchanged between these commands. The cache records a SHA-256 digest and task IDs, and loading verifies both against the student input and split. Existing teacher checkpoints without a stored seed require an independent check of the teacher training split.

```bash
DATA=data/families_pilot.jsonl
python -m instant_svm.cross_encoder --jsonl "$DATA" --base checkpoints/tiny \
    --device cpu --steps 1000 --tasks-per-step 8 --n-pos 2 --n-hneg 2 --n-eneg 0 \
    --lr 0.00015 --seed 42 --output checkpoints/cross_tiny_pilot.pt --skip-bench
python -m instant_svm.distill --jsonl "$DATA" --checkpoint checkpoints/cross_tiny_pilot.pt \
    --output checkpoints/teacher_pilot.npz --device cpu --seed 42
python experiments/teacher_pairs.py "$DATA" checkpoints/teacher_pilot.npz > results/tiny_teacher_pairs.json
```

Hold the student data, steps, seed, oracle alignment and checkpoint selection fixed. The first student receives no cross-encoder loss. The other two differ only in which teacher pairs are admitted.

```bash
train_student() {
    name="$1"
    shift
    python -m instant_svm.train --augmentation none --no-public --synthetic-jsonl "$DATA" \
        --embed-model checkpoints/tiny --cone-center --trainable-layers -1 \
        --lr 0.001 --backbone-lr 0.0001 --steps 300 --eval-every 100 --batch-size 16 \
        --seed 42 --run-name "$name" --metrics-out "results/$name.json" "$@"
}
train_student tiny_baseline
train_student tiny_unfiltered --teacher-cache checkpoints/teacher_pilot.npz --teacher-weight 0.02
train_student tiny_filtered --teacher-cache checkpoints/teacher_pilot.npz --teacher-weight 0.02 --teacher-filter
```

Score the teacher and all three students on the same validation families and canonical OOD-40 tasks.

```bash
python -m instant_svm.eval_families --jsonl "$DATA" --seed 42 --device cpu \
    --cross-checkpoint checkpoints/cross_tiny_pilot.pt \
    --checkpoints checkpoints/tiny_baseline.pt checkpoints/tiny_unfiltered.pt checkpoints/tiny_filtered.pt \
    --output results/tiny_teacher_families.json
```

For larger experiments choose the target encoder explicitly and repeat teacher scoring after changing the data or split. A new student seed changes the family split in this training pipeline. A teacher trained on that split should be regenerated to keep validation families unseen.
