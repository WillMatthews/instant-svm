# Calibrating the decision threshold

The classifier ranks texts by the margin $s=w^Tx+b$. Adding a constant to every score changes the decision boundary and preserves ordering within a task. This experiment chooses one constant for the whole model. It targets macro F1 at zero. It does not estimate probabilities, and the best offset can change with class prevalence.

## Reproducing the v2 run

Use a local v2 training checkpoint or reconstruct one from the [published model](https://huggingface.co/willalexm/instant-svm/tree/3249bd02aaee5ea191ef8eb30143daae408c2231). The following commands assume the project dependencies are installed.

```bash
python - <<'PY'
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

model = Path(snapshot_download("willalexm/instant-svm",
    revision="3249bd02aaee5ea191ef8eb30143daae408c2231",
    allow_patterns=["config.json", "model.safetensors"]))
Path("checkpoints").mkdir(exist_ok=True)
torch.save({"config": json.loads((model / "config.json").read_text()),
            "state_dict": load_file(model / "model.safetensors")}, "checkpoints/v2.pt")
PY
python -m instant_svm.calibration --checkpoint checkpoints/v2.pt \
    --development-jsonl evals/phrasings_heldout.jsonl --output results/calibration_v2.json
python -m instant_svm.eval_negation --checkpoint checkpoints/v2.pt --output results/negation_v2.json
```

The calibration run treats all 200 synthetic held-out tasks as development data, using only their canonical prompts. They are no longer an independent test of the adjusted classifier. Each task has equal weight. The sweep considers the intervals between all distinct development scores and keeps zero if it ties for best F1. It applies the fitted shift unchanged to OOD-5 and OOD-40. Both reports use the benchmark convention that a margin strictly above zero is positive.

The negation diagnostic runs on the unadjusted model. It compares three directly compiled negations with sign reversal of their manually matched affirmative rules. This is a test of three specific prompts on their stated domains. It makes no automatic changes to user instructions.

## Does the fitted boundary transfer?

The [v2 report](../results/calibration_v2.json) gives a shift of **−0.04787**. The table shows the original classifier followed by the adjusted classifier. All metrics are macro averages.

| Data | AUC, unchanged | F1 | Precision | Recall | Hard-negative accuracy |
|---|---:|---:|---:|---:|---:|
| Development, 200 tasks | 0.965 | 0.9149 → 0.9162 | 0.882 → 0.887 | 0.957 → 0.953 | 0.838 → 0.846 |
| OOD-5 | 0.965 | 0.8957 → 0.8950 | 0.881 → 0.889 | 0.915 → 0.905 | 0.824 → 0.840 |
| OOD-40 | 0.857 | 0.7447 → 0.7408 | 0.741 → 0.752 | 0.796 → 0.779 | 0.637 → 0.658 |

The fitted boundary reduced false positives on both test sets. The accompanying recall loss erased the small development F1 gain. Keep the original v2 boundary as the default. The [family pilot](e5-pilot.md) uses different development tasks and should be interpreted separately.

## Deploying the shift

Select a calibration set with class prevalence and negative examples representative of the intended application. Check the precision, recall and hard-negative trade-off before opting in. Refit after changing the checkpoint.

```python
import json
from pathlib import Path

from instant_svm.calibration import shift_bias

report = json.loads(Path("results/calibration_v2.json").read_text())
adjusted = shift_bias(svm, report["bias_shift"])
adjusted.save("adjusted.json")
```

Apply the shift once. The saved classifier uses the original weights. With multiple planes the same shift is added to every bias. The log-sum-exp score therefore changes by that same amount. The library's `GeneratedSVM.predict` treats exact zeros as positive. Use `adjusted.score(x) > 0` to reproduce the benchmark's tie convention.

## Negation diagnostic on the published model

The [per-task results](../results/negation_v2.json) use 45 texts per prompt. The affirmative rules were manually specified. The flipped rule scores each text with the negative of the affirmative margin.

| Prompt | Direct AUC | Flipped AUC | Direct F1 | Flipped F1 |
|---|---:|---:|---:|---:|
| NOT about sports | 0.630 | 0.972 | 0.565 | 0.784 |
| Customer message without a question | 0.964 | 1.000 | 0.889 | 0.800 |
| NOT about the weather | 0.606 | 1.000 | 0.565 | 0.952 |

Every ranking improved on these three prompts. Macro hard-negative accuracy fell from 0.667 to 0.600. For the customer-message task, inversion orders every positive above every negative but still classifies too many questions as positives at zero. A classifier can therefore benefit from a better representation of the rule and still need a separate threshold adjustment. The experiment gives no reason to flip scores for exclusions like “bug report except crashes”, where both conditions matter.

For a known exact complement, use the single-plane classifier's `complement()` method. It negates both weights and bias and leaves the original classifier unchanged. Exact zero margins remain tied. A soft OR of multiple planes cannot be complemented this way.

```python
sports = net.generate_svm(cfg["desc_prefix"] + "Detect when a piece of text is about sports")
not_sports = sports.complement()
not_sports.save("not_sports.json")
```

## Learning an intercept for each rule

[The v3 experiment](../experiments/v3_calibrate.py) asks whether a rule's weights and its behaviour on a common reference corpus can predict how far its decision boundary is displaced. A learned correction may vary across rules. It stays fixed across every text scored by one rule, so it preserves within-task ranking. This protocol requires background margins at compile time. A fixed set of cached reference vectors suffices.

### Inputs and reproduction

For each checkpoint, prepare two disjoint task sets and score both against the same independent background sample. Keep the texts of every related task family in one split. Avoid using test passages in the background. Each NPZ has the following arrays, with one row per task.

| Key | Shape | Meaning |
|---|---|---|
| `scores` | tasks × max texts | Original task margins, padded with NaN |
| `labels` | tasks × max texts | 1 positive, 0 hard negative, 2 easy negative, −1 padding |
| `background` | tasks × 256 | Margins on a common unlabelled reference corpus |
| `weights` | tasks × 768 | Linear classifier weights |
| `bias` | tasks | Original intercepts |
| `groups` or `family_id` | tasks | Optional globally unique family identifiers, numeric or fixed-width strings |

Each task needs both positives and hard negatives. The background and weight dimensions can vary across experiments. The two splits must use the same model. The script checks group overlap when both files have group identifiers. With no identifiers it uses contiguous folds, which can split related tasks. Supply groups whenever possible.

```bash
OPENBLAS_NUM_THREADS=1 python -m experiments.v3_calibrate \
    --fit development.npz --test ood40.npz --out results/v3_calibration.json
```

### Fitting and selection

The training target for each development task is the negative midpoint of its mean positive and mean hard-negative margins. This places the boundary halfway between the two class means and gives both classes equal influence. Easy negatives contribute to evaluation, including F1, but do not influence this target.

* **Global** uses the average midpoint correction across development tasks. This comparison uses the same target as the learned model. The earlier v2 experiment instead sweeps thresholds for macro F1.
* **Learned** fits ridge regression to the task's original bias, weight norm and unit direction, plus the mean, standard deviation, positive fraction and five quantiles of its background scores. The summary statistics are standardised on the fitting fold and clipped at four standard deviations. The unit direction is scaled so that its squared norm equals the number of summary features. Predictions are limited to the fitting targets' 2.5th and 97.5th percentiles.

Each method gets a separate shrinkage factor based on one out-of-fold prediction per development task across up to five folds. Candidate factors are 0, 0.125, 0.25, 0.5, 0.75 and 1. Reject any factor that costs more than two percentage points of development recall or hard-negative accuracy against zero shift. Choose the smallest remaining factor within 0.001 macro F1 of the best eligible value. These checks bound the trade-off on development data only. Performance can still deteriorate on a new distribution.

The report's `test` section compares `unshifted`, `global` and `learned` with their unshrunk `global_full` and `learned_full` diagnostics. No test labels or test margin statistics enter the shift prediction. AUC is computed once because every correction translates an entire row of margins by a constant. The report includes the selected `learned_shifts` in test row order. Apply each with `shift_bias` exactly once to its own compiled rule. A zero selected factor retains the original classifier.
