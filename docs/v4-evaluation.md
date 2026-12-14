# Evaluating the v4 mixture and data-size sweeps

[The evaluator](../experiments/v4_eval.py) compares the v4 sweep with released v2 and its matched control, `v4_mix000`. The control starts from v2 and continues training on v3 examples only. Differences against v2 include the effect of further training. Differences against the control are more informative about changing the training mixture.

## Reproduction

Run from the repository root in the GPU workspace after [preparing the v3 splits](../experiments/v3_prepare.py), [gating v4](../experiments/v4_gate.py) and [training the sweep](../experiments/v4_train.py). Keep the original background, development, calibration and test files. All students use the same frozen E5-base passage vectors. The script embeds each distinct passage once per run.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 python -m experiments.v4_eval \
    --heldout --out results/v4_eval.json
```

By default the script includes every numbered `v4_mix` and `v4_size` safetensors checkpoint under `checkpoints/`. It includes the `v4_legacy`, `v4_specific`, `v4_general` and `v4_matched` diagnostic controls when present. Run it after all intended checkpoints have finished. To reproduce a subset, supply stems such as `--models v4_mix000 v4_mix050 v4_mix100`. The report records the SHA-256 of the development file and includes available training manifests. It rejects mismatched development hashes.

## Model selection and reporting

1. Score each candidate on the first description of each task in `data/v4_dev.jsonl`. Select the highest mean per-task ROC AUC. Ties go to the first listed candidate. Released v2 and the four diagnostic controls are ineligible. The 0% v4 mixture is eligible. The fixed v4 development distribution favours transfer to tasks resembling v4.
2. Evaluate all frozen models on the same canonical descriptions. Report per-suite means of ROC AUC, F1, precision, recall and hard-negative accuracy. Margins strictly above zero count as positive. A task with no positive predictions gets zero precision.
3. Evaluate alternative descriptions for v2, the matched control if present and the selected model. The JSON field `phrasing` lists one summary per alternative in input order, excluding the canonical description. No alternative descriptions enter model selection.
4. Use only the selected model for the two calibration experiments below. Neither affects the canonical comparisons.

| Report key | Scope | Unit resampled |
|---|---|---|
| `ood5` and `ood40` | Existing small regression suites | Task |
| `challenge` | [60 constructed tasks](../evals/v3_challenge.md) | Task |
| `real` | [Commons questions](v3-real.md), 80 rules | 10 families |
| `informal` | [OpenAssistant requests](v3-real.md), 24 rules | 6 families |
| `heldout` | 200 earlier v2 phrasing tasks, enabled with `--heldout` | Task |
| `genre_test` | V3 genre split, canonical only, omitted with `--skip-genre` | Family |

The v3 genre split is a cross-set diagnostic. The same genre labels can occur in v4 training. The optional v2 tasks previously served in a separate threshold experiment and the earlier suites have informed model design. Treat them as regression checks.

The `paired` section reports differences in canonical AUC and F1 against each available baseline. Within each family, average rule-level differences before drawing 10,000 bootstrap samples of whole families with replacement. The reported limits are the 2.5th and 97.5th percentiles. They describe variation across sampled groups. They omit training-seed variation, model selection and multiple-comparison uncertainty. Intervals based on five, six or ten groups are especially fragile.

## Calibration

Both procedures use the 2,048 v3 rules in `data/cal.jsonl`, disjoint by family from development and evaluation. These rules may differ from application data in prevalence and difficulty.

* **Probability calibration** compares the sigmoid of each raw margin with a [positive-slope Platt map](../instant_svm/probabilities.py). Each task gets equal weight. The report includes Brier score, log loss and expected calibration error in ten equal-width bins. Lower values are better. This fit never changes the decision threshold.
* **Decision calibration** separately compares the original margin with a global shift and a learned per-task shift. [Grouped cross-validation](calibration.md#learning-an-intercept-for-each-rule) chooses the shrinkage factors. The learned adjustment depends on the compiled classifier and margins on 256 fixed training passages. It uses no target labels or target-text statistics. Read F1 alongside recall and hard-negative rejection to see which errors changed.

Both transformations preserve within-task ordering. The original `tests` section therefore supplies the AUC for both calibration experiments.
