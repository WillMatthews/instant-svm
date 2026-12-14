# Testing rule changes on shared texts

This CPU pilot checks how the training options behave with a small encoder. It uses `prajjwal1/bert-tiny` (128 dimensions), a frozen mean-pooled text encoder and a separate fully trainable copy for instructions. The resulting classifier contains 129 floats. The E5-base model uses a different embedding space, so these runs cannot establish an improvement over the published v2 weights.

## Experimental design

The pilot file was a local snapshot **before** the second labelling pass. It contains 160 families, with 24 texts and eight rules per family. The rules are two independent predicates, their complements, their conjunction, their inclusive disjunction and both directed exclusions. Each rule has four descriptions. The pilot's SHA-256 is `d56e1aad20338d69a1217bae4484edc1dae031791512b36df6a4c4812966f611`. Repeating the recipe on the audited dataset changes both the examples and split.

A seeded shuffle of family IDs holds out 16 whole families (128 rules) for validation. No sibling of a validation rule enters training. The remaining 144 families supply 1,152 training rules. The 3,456 training texts and 384 validation texts had zero overlaps after lowercasing and removing non-alphanumeric characters. Every student has 300 updates with 16 prompts per update. Validation runs every 100 steps. Checkpoint selection maximises the mean of validation AUC and F1 at zero. Validation therefore describes checkpoint selection performance. OOD-40 is an external comparison and has also informed the design of these experiments.

The baseline draws one rule per slot. Even in the baseline, sibling rules share source texts across the dataset. The optional family sampler allows a separate comparison of **presenting two rules on identical texts in the same update**. It also stratifies sampling by the pair of labels. Each nonempty combination of positive and negative labels gets approximately the same number of examples. No unlabelled background texts are added as negatives for family tasks, because unrelated texts may satisfy a negated rule.

With consistency training, a pair occupies two slots in the same batch. A paraphrase sees the same labels and incurs mean squared score difference. A complement sees inverted labels and incurs mean squared score sum. The sampler uses an authored sibling when its labels are the exact reverse on the same texts. Otherwise it explicitly inverts the whole instruction. Both rows retain supervised loss. At fixed batch size this changes the number of distinct tasks as well as the loss. A paired control with no consistency penalty would be needed to separate these effects.

The legacy augmentation reproduces the original short-concept templates. Repaired augmentation quotes complete rules, negates the whole predicate and restricts unions on family data to siblings. A union that covers all family examples falls back to an atomic task. Thus the repaired and legacy runs differ in wording and label construction.

## Diagnostics

[The family evaluator](../instant_svm/eval_families.py) uses every labelled example in each rule and aligns sibling scores by text. It averages within a family first. Joint accuracy requires both predicted labels on a text to be correct.

- **Complement** measures joint accuracy on exact opposite rules. A model that never changes its decision scores zero.
- **Changed** and **unchanged** split the remaining pairs according to whether the two ground-truth labels differ for a particular text. Success requires changing decisions selectively.
- **Paraphrase agreement** compares each alternative wording with the canonical decision. Always predicting one class gets perfect agreement, so the evaluator also reports paraphrase F1.

## Pilot results

[Saved metrics](../results/tiny_families.json) for one seed per recipe. OOD-40 uses the canonical instruction. Hard-negative accuracy is the fraction of adversarial negatives rejected at zero.

| Augmentation | Validation AUC | Validation F1 | Complement joint accuracy | OOD-40 AUC | OOD-40 F1 | OOD-40 hard-negative accuracy |
|---|---:|---:|---:|---:|---:|---:|
| [None](../results/tiny_baseline.json) | 0.672 | 0.523 | 0.328 | 0.686 | 0.557 | 0.536 |
| [Legacy](../results/tiny_legacy.json) | 0.674 | 0.531 | 0.365 | 0.673 | 0.599 | 0.426 |
| [Repaired](../results/tiny_repaired.json) | 0.659 | 0.539 | 0.315 | 0.676 | 0.626 | 0.397 |

The repaired recipe increased OOD-40 F1 by 0.069 over no augmentation, but rejected 13.9 percentage points fewer hard negatives. Ranking slipped by 0.010 AUC. Joint accuracy on exact complements also fell. The small model shows a shift in the decision tradeoff, with no evidence here of better ranking or better handling of complements. Validation paraphrase F1 varied only from 0.504 to 0.508 across the three recipes.

## Running the ablations

See [the distillation setup](distillation.md#reproduce-the-small-cpu-experiment) for model preparation. Point `MODEL` to a local Bert-tiny directory with a BERT configuration, tokenizer and pretrained weights. Set `DATA` to a family JSONL file. The saved [baseline settings](../results/tiny_baseline.json) include all optimiser and sampling arguments.

```bash
MODEL=checkpoints/tiny
DATA=data/families_pilot.jsonl

run_ablation() {
    local name="tiny_$1"
    shift
    python -m instant_svm.train --no-public --synthetic-jsonl "$DATA" \
        --embed-model "$MODEL" --cone-center --trainable-layers -1 \
        --lr 0.001 --backbone-lr 0.0001 --steps 300 --eval-every 100 \
        --batch-size 16 --seed 42 --run-name "$name" \
        --metrics-out "results/$name.json" "$@"
}

run_ablation baseline --augmentation none
run_ablation legacy --augmentation legacy
run_ablation repaired --augmentation repaired

python -m instant_svm.eval_families --jsonl "$DATA" \
    --checkpoints checkpoints/tiny_{baseline,legacy,repaired}.pt \
    --output results/tiny_families.json
```

The `--augmentation none` option disables random OR and NOT examples. It retains any explicitly labelled compositions in the file and any requested consistency pairs. To combine family sampling and consistency penalties, use a family probability below one so some slots remain available for consistency pairs.

For separate family and consistency experiments the available controls are `--family-prob 1`, `--paraphrase-weight 0.02`, and `--complement-weight 0.02`. The three CPU augmentation runs above leave these options at zero.
