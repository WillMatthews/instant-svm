# E5 experiments on shared rule families

## Design

The [GPU pilot](../experiments/e5_pilot.sh) uses 512 audited families that were ready during generation. The seed-42 split reserved 51 whole families (408 rules) for validation. All 3,688 training rules came from the other 461 families. Training and validation together contain 11,949 distinct texts. This sample covers about 12% of the [new dataset](families.md).

The students start at the public v2 checkpoint, keep its background centering vector and fine-tune on the family sample alone. Each run receives 300 updates with 32 prompts per step. The checkpoint with the higher mean of validation AUC and F1 at steps 150 and 300 wins. The family evaluation therefore measures development performance. OOD-40 is external to the training corpus but has informed the experiment design. One seed cannot establish which small differences will repeat.

The cross-encoder starts at E5-base and trains for 1,000 updates with 12 rules per step. We cache its scores on canonical training instructions, then add [pairwise margin distillation](distillation.md) at weight 0.02. In the [training pair audit](../results/e5_teacher_pairs.json), 424,301 of 441,200 positive–negative pairs are correctly ordered (96.2%). Filtering drops the remaining 3.8%. Even the two exclusion rules retain more than 94% of their pairs. This measures training fit. The teacher also sees each pair jointly at inference, while a student only needs the compiled plane and the cached text vectors.

## Matched training comparisons

[Full family diagnostics](../results/e5_families.json) average each metric over families. “Both correct” requires correct decisions on the same text for a rule and its exact complement. The OOD columns use the 40 canonical prompts. Each row after the control changes one aspect of family fine-tuning.

| Model | Family AUC | Family F1 | Both correct | OOD AUC | OOD F1 | OOD hard-negative accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Released v2 | 0.813 | 0.553 | 0.488 | 0.857 | 0.745 | 0.637 |
| Cross-encoder teacher | 0.945 | 0.808 | 0.826 | 0.815 | 0.683 | 0.562 |
| Fine-tuned control | 0.895 | 0.729 | 0.657 | 0.874 | 0.770 | 0.580 |
| Legacy OR and NOT | 0.897 | 0.727 | 0.661 | 0.876 | 0.777 | 0.605 |
| Repaired OR and NOT | 0.889 | 0.729 | 0.654 | 0.872 | 0.775 | 0.596 |
| Paired sibling rules | 0.893 | 0.725 | 0.657 | 0.874 | 0.778 | 0.610 |
| Paraphrase consistency | 0.891 | 0.725 | 0.649 | 0.870 | 0.779 | 0.610 |
| Complement consistency | 0.889 | 0.722 | 0.672 | 0.870 | 0.772 | 0.590 |
| Both consistency terms | 0.887 | 0.724 | 0.657 | 0.867 | 0.776 | 0.580 |
| Filtered distillation | 0.895 | 0.727 | 0.669 | 0.879 | 0.780 | 0.626 |
| Unfiltered distillation | 0.895 | 0.727 | 0.669 | 0.879 | 0.780 | 0.626 |

The teacher leads on the family distribution and trails the released v2 model on OOD-40. Its ranking signal transfers modestly to the students. Filtered and unfiltered students are effectively tied. Explicit complement pairing has the strongest joint complement accuracy among the students but loses some OOD ranking performance. Presenting sibling rules together helps hard-negative rejection against the control. Repaired augmentation has clearer semantics but did not outperform legacy augmentation in this E5 run.

## What changed on OOD-40?

The most useful candidate for further testing is a **75% update toward the unfiltered distilled student**. We interpolate each floating-point model parameter once, ahead of inference. The compiled classifier still occupies 769 floats. The blend is exploratory. We inspected OOD results for several fractions and have no untouched test set for choosing between them.

| Model | Canonical AUC | Rephrased AUC | F1 at zero | Hard-negative accuracy |
|---|---:|---:|---:|---:|
| Released v2 | 0.857 | 0.831 | 0.745 | 0.637 |
| Family fine-tuning without a teacher | 0.874 | 0.853 | 0.770 | 0.580 |
| Family fine-tuning with unfiltered teacher | 0.879 | 0.858 | 0.780 | 0.626 |
| 75% update with unfiltered teacher | 0.883 | 0.858 | 0.781 | 0.616 |

F1 and hard-negative accuracy use canonical prompts. The [paired comparison](../results/e5_paired.json) resamples 40 tasks with replacement 50,000 times. The blend improved 24 canonical tasks and declined on 16. Its mean AUC change against v2 was +0.0262 (95% task-bootstrap interval +0.0062 to +0.0495). These intervals omit training-seed variation and model selection. Against matched fine-tuning, adding the teacher alone changed AUC by +0.0053 (−0.0003 to +0.0117). The latter estimate is compatible with little or no gain.

The blend's largest gain came from other genres (+0.089), followed by logic (+0.022). Workplace barely moved and tone fell by 0.006. Code comments about known limitations went from 0.520 to 0.802 and vegan recipes from 0.656 to 0.860. Excluding crashes from bug reports improved from 0.526 to 0.726. The non-remote job posting detector fell from 0.856 to 0.764 and NOT about weather from 0.606 to 0.546. [Exact complement compilation](calibration.md) remains worth testing when the full predicate can be inverted. On OOD-5 the blend lost AUC (0.965 to 0.957), F1 (0.896 to 0.868) and hard-negative accuracy (0.824 to 0.704). Keep v2 available for these applications.

### Threshold calibration

For each [interpolation run](../results/e5_interpolation.json), the [calibration code](../instant_svm/calibration.py) separately fits a constant offset to maximise macro F1 on the 408 validation rules. No OOD labels enter the fit. This targets decisions at zero, not probability calibration. A positive shift increases recall. For the 75% unfiltered update the fitted shift was +0.29954.

| OOD-40 | AUC | F1 | Precision | Recall | Hard-negative accuracy |
|---|---:|---:|---:|---:|---:|
| Original boundary | 0.883 | 0.781 | 0.750 | 0.847 | 0.616 |
| Shifted boundary | 0.883 | 0.796 | 0.724 | 0.917 | 0.546 |

The offset leaves rankings unchanged. OOD-5 F1 fell from 0.868 to 0.846. Fitting a separate offset for v2 on the same family development data also hurt OOD-40 F1 (0.745 to 0.740). The candidate leaves its threshold unchanged by default. Use a calibration population with the intended class prevalence and false-positive costs.

## Reproduction

The early snapshot omitted one family whose audit had yet to finish. Regenerate the exact input below. This download requires no OpenAI calls.

```python
import hashlib
import json
from pathlib import Path
from datasets import load_dataset

data = load_dataset("willalexm/instant-svm-tasks", "families_v3", split="train",
                    revision="4a0f88bf317d2bab473c6648892b6e0f6a48b871")
path = Path("data/e5_pilot.jsonl")
path.parent.mkdir(exist_ok=True)
with path.open("w") as f:
    for row in data:
        if row["family_id"] <= "v3-0553" and row["family_id"] != "v3-0541":
            print(json.dumps(row, ensure_ascii=False), file=f)
assert hashlib.sha256(path.read_bytes()).hexdigest() == "3de7e4c6fc5302d70b57fb475b48d0429a0c0ef3de36bab4ce685df88c7c8da8"
```

Run from the project root in a fresh experiment workspace with CUDA. The run used one RTX 5090. The script reuses an existing teacher cache when available. Use a separate workspace for different teachers or datasets.

```bash
INSTANT_SVM_GPU_FRACTION=0.90 bash experiments/e5_pilot.sh
python -m experiments.interpolation --students checkpoints/e5_{baseline,filtered,unfiltered}.pt
```

The [tiny CPU runs](composition-pilot.md) used a smaller pre-audit snapshot and a different encoder. Compare the students within each experiment.

## CPU performance

The [benchmark](../experiments/benchmark_cpu.py) uses deterministic synthetic arrays, verifies exact equality, and takes medians over seven repeats on a Core i7-1255U laptop. Run it with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.benchmark_cpu --output results/cpu.json`.

| Operation | Previous | Updated |
|---|---:|---:|
| Score 440 canonical and alternate OOD-40 prompts on cached 768-dimensional embeddings | 37.21 ms | 4.92 ms |
| Read compressed task arrays from memory for 1,280 synthetic 128-dimensional classifiers | 246.36 ms | 8.50 ms |
| Compressed size of these task arrays | 1,530,011 bytes | 682,150 bytes |

[Raw results](../results/cpu.json). These isolated timings exclude transformer inference, evaluation metrics and disk access. The first optimisation reuses a stacked passage matrix across prompt variants. The second packs variable-length indices and weight matrices by split, replacing thousands of ZIP entries. Existing caches remain readable. Training also reuses validation indices, shares logits across losses and skips scalar transfers on non-reporting steps. Those changes have no isolated timing measurements.

## Using the candidate locally

After the GPU recipe, run the paired evaluation and build a standalone training-format checkpoint. The build step reads the saved unfiltered student and v2, then interpolates once. No cross-encoder or additional parameter averaging is needed in the demo.

```bash
python -m experiments.paired_eval
python -m experiments.build_candidate
python -m instant_svm.demo --checkpoint checkpoints/e5_blend75.pt \
    --description "Detect bug reports excluding crashes" \
    --texts "My cart shows double the actual price" "The app closes every time I tap save" \
    --bias-shift 0.29954 --save-svm example.json
```

The local copy from the GPU is `checkpoints/e5_unfiltered.safetensors`. To rebuild from that format, use `python -m experiments.build_candidate --student checkpoints/e5_unfiltered.safetensors`. Checkpoints are ignored by git. Only the dataset was published.

This example also illustrates a remaining failure. On the laptop the adjusted classifier rejected both examples, missing the pricing bug. For a known exact inverse such as all non-sports messages, supply the affirmative rule and `--complement`. An optional `--bias-shift` then applies to the final margin.
