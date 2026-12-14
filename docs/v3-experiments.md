# Scaling Instant-SVM to the combined v3 data

## Recommendation

Keep **v2** as the general release. The new models often rank examples better but still accept too many hard negatives at the default boundary. The development-selected candidate improved the rankings of human-written questions and requests, yet lost 40 percentage points of hard-negative accuracy on the five original tasks. That trade-off is too large for a drop-in replacement.

The [full score tables](v3-tables.md) cover 17 trained students, three parameter blends, the cross-encoder and released v2. The [raw results](../results/v3_eval.json) include precision, recall, threshold comparisons, paired intervals and calibration curves. A [separate CPU replay](../results/v3_candidate_cpu.json) reproduced all three new canonical AUC and F1 results to three decimal places.

| Canonical AUC | v2 | Development winner | Mixed v2/v3 | Longer fine-tune | Cross-encoder |
|---|---:|---:|---:|---:|---:|
| Unseen genres | .756 | **.923** | .885 | .917 | .966 |
| Agent-authored challenge | .783 | .784 | **.812** | .798 | .822 |
| Parliamentary questions | .718 | .852 | .810 | **.853** | .928 |
| OpenAssistant prompts | .786 | .867 | .842 | **.881** | .825 |
| OOD-40 | .857 | .854 | **.893** | .886 | .882 |
| OOD-5 | **.965** | .914 | **.965** | .956 | .930 |

Bold indicates the highest displayed value among these single-plane models. The cross-encoder evaluates each prompt and passage together. The student only needs cached passage embeddings after compilation.

### What changed with scale

The selected `scratch` model started from pretrained E5-base and a new head. Its AUC gain relative to v2 on unseen genres was .167 (95% family bootstrap interval .163 to .171). Gains on Commons and OpenAssistant were .134 (.092 to .170) and .081 (.043 to .127). The challenge difference of .001 (−.040 to .047) is inconclusive. On OpenAssistant, F1 **fell** from .538 to .525 despite the AUC gain. Recall reached .953 while precision was only .381.

At 800 updates the quarter-pool control nearly matched full-pool AUC on held-out genres (.896 versus .898). Doubling the full-pool fine-tuning schedule raised it to .917. For this recipe, more updates made a larger difference than making more rules available at a fixed update count. The large prompt encoder scored .921 on those genres and .777 on OpenAssistant. It did not justify the extra inference cost in this comparison.

The most promising general-purpose **follow-up** is the mixed model. Its OOD-40 F1 rose from v2's .745 to .795 and its hard-negative accuracy from .637 to .706. But on OOD-5 it rejected .712 of hard negatives versus .824 for v2, and on Commons .417 versus .561. This observation follows test inspection. Before promoting it, repeat across seeds and validate on a new target sample with an operating point chosen for the expected false-positive cost.

### What transferred from the teacher

The [teacher audit](../results/v3_pairs.json) found 7,552,167 correctly ordered pairs out of 7,793,000 in training. The teacher also ranked unseen-genre examples well (.966 AUC). Standard distillation changed student AUC by +.009 on the challenge across three seeds, −.006 on Commons, −.007 on OpenAssistant and +.001 on OOD-40. Filtering wrongly ordered pairs had little effect. Reducing the weight or halving the targets modestly improved some results. Explicitly covering all training rules twice also yielded no broad distillation gain. With a fresh head, distillation reduced AUC on every suite. Retain the cross-encoder as a comparator and leave the teacher loss off by default.

### Calibration and logical operators

On the development winner, the grouped calibration procedure selected zero shift for both global and learned intercepts. Positive-slope Platt scaling improved unseen-genre Brier score from .141 to .124 and Commons from .181 to .170. It worsened challenge Brier score from .201 to .213. The demo displays probabilities only on request.

After inspecting the test results, we ran an [exploratory diagnostic](../experiments/v3_transfer.py) using 200 earlier held-out v2 instructions for fitting thresholds. On the mixed model the learned adjustment again selected zero. For the longer run an F1-fitted shift of −.357 raised OpenAssistant F1 from .528 to .585 but lowered Commons F1 from .701 to .650. These [follow-up results](../results/v3_transfer.json) show why thresholds need calibration examples representative of the application. Run `python -m experiments.v3_transfer` after training to reproduce this diagnostic.

When the caller supplies the exact affirmative predicate, negating its plane raised candidate AUC on Commons inverses from .693 to .947. F1 fell from .689 to .643. Combining two supplied predicates by taking the minimum of one score and the negative of the other raised unseen-genre exclusion AUC from .908 to .929. This assumes the logical structure is already known. It is not an automatic parser for arbitrary instructions.

### Local artifacts

The selected candidate, mixed model, longer fine-tune and distilled control are available locally as `checkpoints/v3_candidate.pt`, `checkpoints/v3_mixed.pt`, `checkpoints/v3_long.pt` and `checkpoints/v3_distilled.pt`. Build the alternatives after training with `python -m experiments.build_v3_candidate --variant mixed` (also `long` or `distilled`). The cross-encoder tensors are in `checkpoints/v3_cross.safetensors`. The local `checkpoints/v3_teacher.npz` cache corresponds to `data/v3_verified_pool.jsonl`. The dataset digest and every training ID matched the independently reconstructed split.

## Evaluation protocol

We froze the new test sets and selected the candidate solely by canonical AUC on 1,024 development rules. Seed 42 was eligible for selection. Seeds 17 and 91 check reproducibility of the matched control and distillation comparison. The larger encoder is a separate diagnostic because it requires a different prompt model. No threshold or interpolation fraction was fitted on the new tests.

The [training snapshot](https://huggingface.co/datasets/willalexm/instant-svm-tasks/tree/04e67c65ff838238cf20b6184ddeb2f819d7f2aa) contains 83,648 rules. A seeded sample of 32 out of 320 genre labels reserves 9,360 rules (1,170 families). Holding out labels cannot rule out stylistic overlap. We split the remaining 74,288 rules by family. The 66,864 training rules (8,358 families) are available to the student and teacher. Of the 7,424 validation rules, the first 1,024 serve model selection, the next 2,048 fit calibration and the remainder stay unused. The order of these splits is fixed across runs. The [split script](../experiments/v3_prepare.py) uses seed 31415 for genres and 42 for families.

[Three new Hugging Face configurations](https://huggingface.co/datasets/willalexm/instant-svm-tasks/commit/bd692fb1743fd3f8c56fdbde21e70bfa08f3ec83) extend the earlier 45 OOD tasks. They are test-only. Download them with the explicit configuration name.

```python
from datasets import load_dataset

repo = "willalexm/instant-svm-tasks"
training = load_dataset(repo, split="train")
tests = {
    name: load_dataset(repo, name, split="test")
    for name in ("ood_challenge_v3", "ood_commons_v3", "ood_prompts_v3")
}
```

| Evaluation | Rules | Independent groups used for resampling | Meaning |
|---|---:|---:|---|
| Unseen genres | 9,360 | 1,170 | Same synthetic generation procedure across held-out genre labels |
| [Challenge](../evals/v3_challenge.md) | 60 | 60 | Agent-authored ambiguous wording, constraints, quantitative boundaries and genre changes |
| [Commons](v3-real.md) | 80 | 10 | Human-authored questions with derived topic and intent labels |
| [OpenAssistant](v3-real.md) | 24 | 6 | Curated crowd-written requests from related intent groups |
| OOD-40 | 40 | 40 | Existing regression test used in earlier experiments |
| OOD-5 | 5 | 5 | Small original regression test |

We average metrics over rules. AUC measures ranking. F1, recall and accuracy on hard negatives use the zero margin unless explicitly adjusted. Accuracy on hard negatives measures how often a near miss is rejected. Rephrasing scores average over alternate descriptions. Paired AUC intervals use 10,000 bootstrap samples of whole families with replacement. They omit variation between training runs. Shared domains can make families dependent, and intervals based on six or ten groups are especially uncertain. We avoid a pooled headline score because the synthetic evaluation would dominate it.

## Training design

All students compile an instruction into 768 weights and an intercept for the same frozen E5-base-v2 passage vectors. We cache each distinct text embedding once. For matched comparisons we use 800 AdamW updates, 96 rules per batch, a randomly selected description, ten positive and ten negative samples with replacement per rule. We train using the class-balanced hybrid BCE and squared hinge loss with weight and residual penalties. We omit the pilot's oracle SVM alignment loss for every variant in this sweep. The pilot and this sweep also differ in batch size, training data and update count.

- **Control** continues from released v2 on the v3 training pool. **Quarter** restricts that pool to the first quarter of shuffled training families. **Mixed** draws each rule from non-held-out v2 gated tasks with probability 0.25. **Long** uses 1,600 updates.
- **Scratch** starts from the pretrained E5-base encoder and a new head. Its backbone and head learning rates are 0.00002 and 0.0005, against 0.000005 and 0.0001 for fine-tuning. It estimates the background mean on v3 training texts. **Large** starts from E5-large-v2 with a frozen E5-base prior and the same passage cache. These comparisons change several aspects of the recipe.
- **Teacher** adds a pairwise margin loss at weight 0.02 to the control. The E5-base cross-encoder trained for 3,000 steps with 16 rules per step. It scored the canonical wording and all training texts for each rule offline. **Filtered** ignores incorrectly ordered teacher pairs. **Light** uses weight 0.005. **Soft** halves the teacher margin targets (temperature 2). This rescales targets in squared error and is distinct from softmax distillation.
- **Coverage** shuffles every eligible rule twice and pads the final batch from another shuffle. The matched distilled version sees the same draws. We also compare scratch training with and without distillation.
- **Blends** make a single offline interpolation, retaining 25% of v2 and 75% of a fine-tuned checkpoint. A deployed classifier still uses one plane.
- **Calibration** fits a global or learned intercept on disjoint calibration families using [grouped cross-validation](calibration.md). The learned model uses rule direction, weight norm, initial bias and margin statistics on 256 training passages. Its inputs exclude test labels. The fitted intercept shifts every score of a task equally, preserving ranking.

## Reproduction

Run in a clean workspace with the repository dependencies. The GPU job used one RTX 5090, PyTorch 2.8.0 with CUDA 12.8, Transformers 4.57.3, sentence-transformers 5.1.2 and datasets 5.0.1. The scripts download public training data and weights. No OpenAI calls are required. Use a clean checkpoint directory for a new experiment since the sweep skips finished files. The teacher script writes the local v2 copy to `checkpoints/v2.pt`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
bash experiments/v3_teacher.sh
python -u -m experiments.v3_train
python -u -m experiments.v3_train --large-only
python -u -m experiments.v3_train --coverage-only
python -u -m experiments.v3_eval
python -m experiments.v3_cpu
```

The [training script](../experiments/v3_train.py) aligns the teacher cache by dataset digest, ordered task IDs and example counts. The [evaluator](../experiments/v3_eval.py) saves the selected checkpoint as `checkpoints/v3_candidate.safetensors` before evaluating the new tests. The cache and local weights are ignored by git. Preserve the dataset revision, ordering and split seed when comparing runs.

## CPU measurements

On the i7-1255U laptop with two PyTorch threads, we measured warm compilation with the released v2 model across the 40 canonical regression prompts. Passage encoding and model loading are excluded. Times are medians for single requests, or per prompt within batches of eight. Timings vary with system load.

| Prompt encoder | ms per prompt | AUC | Decisions changed out of 1,795 |
|---|---:|---:|---:|
| Float32 | 34.4 | 0.857 | 0 |
| Float32, batches of eight | 24.9 | 0.857 | 0 |
| Dynamic int8, feed-forward layers | 20.8 | 0.848 | 109 |
| Dynamic int8, all linear layers in encoder | 14.8 | 0.841 | 100 |

Prefer `generate_svms` with a batch of descriptions when available. The [timings and metrics](../results/v3_cpu_variants.json) show a trade-off for dynamic quantisation of the compiler. The separate storage experiment rounds the compiled weights and reconstructs them in float32 before scoring. It measures storage precision without assuming faster matrix multiplication.

## Probability calibration and inference

For probability estimates we [fit Platt scaling](../instant_svm/probabilities.py) on the same disjoint calibration split. The logistic slope is constrained to be positive. The input is the original margin with no intercept adjustment. We give each task the same total weight and compare against applying a plain sigmoid to the margin. Lower Brier score, log loss and ten-bin expected calibration error are better. The prevalence of positives differs by evaluation set. A map fitted to synthetic families need not give reliable probabilities on another population.

Build a local checkpoint from the selected weights, the v2 architecture configuration and the evaluator's probability estimates. The optional display of probabilities leaves the original decision rule unchanged. A saved SVM JSON contains only the affine classifier and its description and embedding metadata.

```bash
python -m experiments.build_v3_candidate
python -m instant_svm.demo --checkpoint checkpoints/v3_candidate.pt \
  --description 'Detect invitations to dinner' --probabilities \
  --texts 'Have dinner with us tonight?' 'We ate at six.'
```

For a separate latency experiment, replace `--probabilities` with `--int8-encoder`. Dynamic quantisation is opt-in on the CPU. It changes the compiler itself and uses the original passage vectors.

## Evaluate a single checkpoint

The three new benchmarks also run without downloading training data or training a teacher. This command uses the local evaluation files, tests all three wordings and records the family ID for each canonical result.

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -m instant_svm.bench \
  --ood-v3-only --device cpu --checkpoint checkpoints/v3_candidate.pt \
  --output results/v3_candidate_cpu.json
```
