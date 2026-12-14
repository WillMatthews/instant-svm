# instant-svm

**Natural language in, linear SVM out.** One forward pass compiles a task description into a calibrated hyperplane $(w, b) \in \mathbb{R}^{769}$ over frozen `e5-base-v2` embeddings. After that, scoring needs no LLM, only a dot product.

<p align="center"><img src="docs/pipeline.svg" alt="Compile once, score forever" width="100%"></p>

| OOD-40 AUC | OOD-40 F1 | OOD-5 AUC | OOD-5 F1 |
|:---:|:---:|:---:|:---:|
| **0.892** | **0.806** | **0.974** | **0.913** |

<sub>V5 with canonical descriptions and a fixed zero threshold. These regression suites informed model selection. See the [full evaluation](docs/v5.md) for rephrased prompts, human-written text and calibration.</sub>

```python
svm  = hypernet.generate_svm("Detect when a piece of text is happy")
# or "happy msgs", "Excited or joyful messages, but not sarcastic ones",
#    "positive: joyful, excited messages / negative: everything else"
pred = np.sign(svm.w @ embed(texts).T + svm.b)      # 769 floats, no LLM
```

📚 **[Literature review](docs/literature-review.md)** · 📄 **[Paper (PDF)](docs/paper/instant_svm.pdf)** · 🤗 **[Weights on Hugging Face](https://huggingface.co/willalexm/instant-svm)** · 🗂️ **[Dataset on Hugging Face](https://huggingface.co/datasets/willalexm/instant-svm-tasks)** · 🧪 **[12 live zero-shot detectors](EXAMPLES.md)**

> **V5 weights** use the three-way classifier `v5_mix6400`. It improved OOD-40 F1 from 0.745 to 0.806 over v2. On reworded OOD-5 prompts, hard-negative accuracy fell from 88.2% to 81.7%. The [model card](https://huggingface.co/willalexm/instant-svm) includes loading instructions. Earlier weights remain available with `revision="v2"` and `revision="v1"`. The original paper and prior-work comparison describe v1.

## New training data and experiments

The [v5 experiments](docs/v5.md) compare 12 runs across training mixtures, update counts and ranking objectives. A three-way 6,400-step run raised canonical OOD-40 F1 from 0.745 to 0.806 while preserving OOD-5 hard-negative accuracy. Reworded OOD-5 prompts still exposed a regression. See the [ranking and calibration tables](docs/v5-tables.md).

The [v4 scaling study](docs/v4.md) adds [25,439 independent detectors](https://huggingface.co/datasets/willalexm/instant-svm-tasks/viewer/independent_v4/train) with 1.15 million labelled passages. It tests v3 and v4 mixtures, training set size and length bias.

The [v3 study](docs/v3-experiments.md) found stronger ranking on held-out genres and human-written questions, alongside lower rejection of hard negatives on the original five tasks. See the [comparison tables](docs/v3-tables.md) for all 17 students and the cross-encoder.

The [**shared rule families dataset**](docs/families.md) adds 33,672 binary rules over 98,244 distinct texts in the [`families_v3` dataset configuration](https://huggingface.co/datasets/willalexm/instant-svm-tasks/viewer/families_v3/train). Each family tests eight related decisions on the same texts. Split by family to avoid leaking answers.

The [**genre expansion**](docs/genres.md) adds 143,014 distinct texts and 49,976 rules in [`genres_v3`](https://huggingface.co/datasets/willalexm/instant-svm-tasks/viewer/genres_v3/train). The default `combined_v3` loads both releases with 83,648 rules across 320 genre labels and 10,456 families. Hold out entire genres to test transfer to unfamiliar writing styles.

- [Full v3 experiments](docs/v3-experiments.md) cover held-out genres, distillation, calibration and CPU latency. The [new OOD benchmarks](https://huggingface.co/datasets/willalexm/instant-svm-tasks/commit/bd692fb1743fd3f8c56fdbde21e70bfa08f3ec83) add 164 test tasks over 1,312 distinct texts.
- [E5 pilot and CPU benchmarks](docs/e5-pilot.md) compare fine-tuning, shared examples, consistency and cross-encoder supervision.
- [Composition](docs/composition-pilot.md) covers repaired instruction augmentation and complement or paraphrase pairs.
- [Distillation](docs/distillation.md) describes the offline teacher cache and optional pair filtering.
- [Calibration](docs/calibration.md) fits an intercept separately from ranking and evaluates exact negation.

## Method

A hypernetwork $H_\theta$ maps a prompt $p$ to the parameters of a linear classifier over a frozen embedder $\varphi : \text{text} \to \mathbb{S}^{767}$:

```math
f_p(x) \;=\; w_p^\top \varphi(x) + b_p, \qquad (w_p, b_p) = H_\theta(p).
```

<p align="center"><img src="docs/hypernet.svg" alt="Hypernetwork internals" width="100%"></p>

**Residual direction.** The prompt encoder shares its coordinate system with $\varphi$, so the prompt's own embedding is already a weak classifier. We start there and learn only the max-margin correction:

```math
w_p = s\,\hat h_p + \Delta w_p, \qquad \hat h_p = h_p / \lVert h_p \rVert, \qquad \Delta w_p \equiv 0 \text{ at init.}
```

**Analytic cone-centering.** `e5` embeddings are strongly anisotropic. They occupy a narrow cone with mean $\mu$ (estimated over the training texts), $\lVert\mu\rVert = 0.84$ on the unit sphere. A correct bias must cancel $w_p^\top\mu$, which differs for every prompt and is hard to regress. We remove it in closed form:

```math
b_p = b'_p - w_p^\top \mu \quad\Longrightarrow\quad f_p(x) = w_p^\top\big(\varphi(x) - \mu\big) + b'_p .
```

This is exact and costs nothing at runtime, because $\mu$ folds into $b$. The head only has to predict a bias relative to the cone. In practice this moves the zero-shot operating point rather than the ranking: over 3 seeds it adds about 8 points of F1 at $t = 0$ on unseen tasks, with unchanged AUC (see findings).

<p align="center"><img src="docs/cone.svg" alt="Cone-centering geometry" width="100%"></p>

**Function-space training.** We never regress onto target weights. Each step generates $(w_p, b_p)$ for a batch of tasks and scores them directly on positives, adversarial hard negatives, and background negatives (all with cached embeddings):

```math
\begin{aligned}
\mathcal{L} = \mathbb{E}_{p}\Big[&\textstyle\sum_i \alpha_i \big(0.7\,\ell_{\text{BCE}}(y_i f_p(x_i)) + 0.3\,\max(0,\,1 - y_i f_p(x_i))^2\big) \\
&+ \tfrac{\lambda}{d}\lVert w_p\rVert^2 + \tfrac{\lambda_\Delta}{d}\lVert \Delta w_p\rVert^2 + \gamma\big(1 - \cos(w_p, w^\star_p)\big)\Big]
\end{aligned}
```

Here $\alpha_i$ balances the classes within each task, the squared hinge enforces the margin, $\lambda$ is the SVM norm penalty, $\lambda_\Delta$ is a trust region around the semantic prior, and $w^\star_p$ is an oracle `LinearSVC` used for light cosine distillation.

**V2 data** ([`willalexm/instant-svm-tasks`](https://huggingface.co/datasets/willalexm/instant-svm-tasks)). v2 uses 9,982 synthetic binary tasks across 36 domains and pragmatic axes, generated with `gpt-6-luna`, with 440k examples. Each task includes LLM-written *adversarial hard negatives*: near-misses that share surface form but not intent. A 5-fold `LinearSVC` quality gate keeps 9,100 (mean CV F1 0.897). The generator's hard negatives are harder than the earlier ones, so the gate removes more. 200 of these tasks are reserved for the phrasing eval, and training uses the other 8,900.

The descriptions originally came back templated: about 80% began "Detect when", "Check if", "Is this" or "Text that". Each one was rewritten into 14 styles sampled from a menu of 20, such as bare labels, tags, typos, requests to a colleague, persona framing, `positive: … / negative: …` specs and `X but not Y` rules. That gives 15 descriptions per task, with `descriptions[0]` kept canonical. The data has no sentence overlap with the OOD suite.

<sub>v1 used 2,000 `gpt-4o-mini` tasks (1,996 after gating, mean CV F1 0.975), with 6 templated descriptions each.</sub>

---

## Results

**Zero-shot on 5 unseen tasks** (v2, `exp11`, $t = 0$):

| Task | NaiveCos AUC | **instant-svm AUC** | Oracle AUC | F1 | Hard-neg acc |
|---|---:|---:|---:|---:|---:|
| `happy` | 0.828 | **0.998** | 0.984 | 0.964 | 88% |
| `meeting_logistics` | 0.898 | **0.978** | 0.974 | 0.916 | 80% |
| `action_request` | 0.903 | **0.943** | 0.971 | 0.838 | 92% |
| `bug_report` | 0.867 | **0.950** | 0.976 | 0.843 | 68% |
| `urgency` | 0.865 | **0.958** | 0.987 | 0.918 | 84% |
| **mean** | 0.872 | **0.965** | 0.978 | **0.896** | **82%** |

*NaiveCos* scores by $\cos(\varphi(x), \varphi(p))$, the obvious baseline. The *oracle* is a `LinearSVC` trained with 5-fold supervision on the test task itself. On `happy` and `meeting_logistics`, the zero-shot model beats the oracle. v1 (`exp10`) scored a mean AUC of 0.942, F1 0.839 and hard-negative accuracy 79%. On 61 unseen public-dataset tasks, v2 scores F1 0.769 and AUC 0.937, against 0.728 and 0.916 for v1.

### Phrasing robustness

A description shouldn't have to follow a template. [`instant_svm/eval_phrasing.py`](instant_svm/eval_phrasing.py) generates an SVM from each rephrasing of a task and compares it with the canonical "Detect when a piece of text …" description. It uses two sets: the 5 OOD tasks × 10 **hand-written** phrasings ([`evals/phrasings_ood.json`](evals/phrasings_ood.json)), and 200 held-out synthetic tasks × 8 **LLM** phrasings (the dataset's `phrasing_eval` config). The two models in the middle columns separate the two changes: **v2-templated** has v2's data and recipe but only the original templated descriptions (`exp12`).

| Mean AUC (F1 @ $t=0$) | v1 | v2-templated | **v2** |
|---|---:|---:|---:|
| OOD, canonical description | 0.942 (0.839) | **0.967 (0.908)** | 0.965 (0.896) |
| OOD, hand-written rephrasings | 0.916 (0.727) | 0.934 (0.805) | **0.950 (0.840)** |
| Held-out, canonical | 0.892 (0.822) | 0.965 (0.915) | 0.965 (0.915) |
| Held-out, LLM rephrasings | 0.828 (0.789) | 0.938 (0.879) | **0.959 (0.905)** |
| … `positive: … / negative: …` specs only | 0.529 (0.666) | 0.837 (0.778) | **0.966 (0.915)** |
| [12-detector showcase](EXAMPLES.md) (template prompts) | 74/96, 0.897 | **83/96, 0.945** | 80/96, 0.930 |

- **Most of the gain comes from the new data and its scale.** That includes much of the robustness gain: rephrased held-out AUC rises from 0.828 to 0.938 with templated descriptions alone.
- **Varied descriptions add robustness on top**, closing most of the remaining gap between canonical and rephrased descriptions. The gap on held-out tasks shrinks from −0.027 to −0.006 AUC. `positive: / negative:` specs improve from 0.84 to 0.97 AUC. On the hand-written phrasings, F1 at $t = 0$ rises by 0.035.
- **The price** is a small drop on template-style prompts, the style v1 was trained on, and weaker **prompt negation**. On the showcase, `"… is NOT happy"` falls from AUC 1.000 to 0.889, because sad or angry texts that aren't phrased as "not happy" score too low. A plausible cause, not yet verified: the training-time `NOT` augmentation composes less cleanly with free-form descriptions than with templates. Bare 1–3 word labels remain the weakest style (−0.08 AUC on the OOD tasks).

<sub>Single seed per model. The held-out phrasing styles overlap the training augmentation menu, so the hand-written row is the fairer test, though it covers only 5 tasks. Raw results: `results/phrasing_robustness*.json`, `results/exp11_*.json`, `results/exp12_*.json`.</sub>

### A harder test: OOD-40, and other architectures

The 200 held-out tasks come from the same generator as the training data, so they reward imitating `gpt-6-luna`. [**OOD-40**](evals/ood_v2/README.md) is independent: 40 hand-written tasks in 4 groups of 10 (workplace, non-message genres, tone and stance, compositional logic). Each has 10 phrasings and about 45 labelled texts, and none overlap the training data. It is also published as the dataset's `ood_eval` config. [`instant_svm/bench.py`](instant_svm/bench.py) runs every model on the same suites.

| Mean AUC | OOD-40 canonical | OOD-40 rephrased | workplace | genres | tone | logic | held-out (synthetic) |
|---|---:|---:|---:|---:|---:|---:|---:|
| supervised `LinearSVC` (5-fold, ~45 labels) | 0.920 | — | 0.942 | 0.903 | 0.862 | 0.974 | — |
| v1 | 0.828 | 0.783 | 0.922 | 0.772 | 0.864 | 0.756 | 0.892 |
| v2-templated | 0.849 | 0.811 | 0.944 | 0.762 | 0.921 | 0.770 | 0.965 |
| **v2** | **0.857** | 0.831 | 0.941 | 0.754 | 0.926 | **0.807** | 0.965 |
| v2 + mixture of 4 hyperplanes (soft OR) | 0.854 | 0.828 | 0.944 | 0.744 | 0.922 | 0.805 | 0.968 |
| v2 with `e5-large` prompt encoder (+ frozen `e5-base` prior) | 0.853 | 0.836 | 0.944 | 0.743 | 0.925 | 0.800 | 0.965 |
| flow matching over $(w, b)$, conditioned on v2 | 0.767 | 0.763 | 0.893 | 0.698 | 0.880 | 0.598 | 0.950 |
| regression onto $(w^\star, b^\star)$, conditioned on v2 | 0.772 | 0.742 | 0.889 | 0.672 | 0.878 | 0.650 | 0.951 |
| cross-encoder `e5-base` (not a compiled classifier) | 0.850 | **0.844** | **0.955** | **0.827** | **0.963** | 0.654 | **0.993** |

- **The bottleneck is generalising beyond the generator, not capacity.** A cross-encoder reads the description and the text together and is near-perfect on held-out synthetic tasks (0.993), yet matches v2 on OOD-40. Neither a 3× larger prompt encoder nor 4 hyperplanes moves OOD-40 beyond noise.
- **The cross-encoder ignores negation.** It is best on genres and tone but scores negated tasks backwards: AUC 0.17 on "NOT about sports" and 0.24 on "NOT about the weather". v2 gets 0.63 and 0.61 there, which is better but still weak. Negation is the clearest remaining failure for every model. The cross-encoder also needs a forward pass per (description, text) pair, so it gives up the point of this project: one compile, then a dot product per text.
- **Generating weights is worse than generating classifiers.** Flow matching and regression onto supervised $(w^\star, b^\star)$ both lose about 0.09 AUC against the hypernet they are conditioned on, echoing the Write a Classifier result below. The spread of flow samples does flag weak tasks a little (Spearman −0.27 with per-task AUC on OOD-40; −0.29 on held-out). The regression control's spread does not (−0.02), so this is a modest, real uncertainty signal.
- The supervised ceiling is below the hypernets on tone because it sees only about 45 labels per task.

<sub>Single seed per row, 2,000 steps for each hypernet. The `LinearSVC` row is the per-task 5-fold result in `evals/ood_v2/oracle.json`. Raw results: `results/bench_*.json`; the k=4 run is `results/exp13_k4.json`. Code: [`cross_encoder.py`](instant_svm/cross_encoder.py), [`weight_flow.py`](instant_svm/weight_flow.py); `train.py --n-planes 4` and `--backbone-model intfloat/e5-large-v2 --prior-model intfloat/e5-base-v2`.</sub>

**Against prior work.** "Predict a classifier from its description" is an old idea: [Write a Classifier](https://openaccess.thecvf.com/content_iccv_2013/papers/Elhoseiny_Write_a_Classifier_2013_ICCV_paper.pdf) (Elhoseiny et al., 2013) and [Ba et al. (2015)](https://arxiv.org/abs/1506.00511) did it for images. Below, both are re-implemented on the same data, embedder and evaluation, followed by our additions one at a time. *This comparison uses the v1 data (2,000 `gpt-4o-mini` tasks) and its validation split. It hasn't been rerun on v2.*

| Method | Val F1 | Val AUC | OOD AUC | OOD F1 @ t=0 | OOD HN acc |
|---|---:|---:|---:|---:|---:|
| NaiveCos | 0.516 | 0.858 | 0.872 | 0.615 | 0.000 |
| Write a Classifier: ridge from $\varphi(p)$ to supervised $(w^\star, b^\star)$ | 0.774 | 0.944 | 0.896 | 0.641 | **0.872** |
| Ba et al.-style: frozen encoder, MLP → $(w, b)$, trained end-to-end | 0.838 | 0.959 | 0.908 | 0.809 | 0.560 |
| + residual direction prior | 0.863 | 0.968 | 0.921 | 0.815 | 0.624 |
| + cone-centering | 0.861 | 0.972 | 0.920 | 0.808 | 0.568 |
| **+ fine-tuned prompt encoder (full model, v1)** | **0.929** | **0.989** | **0.943** | **0.825** | 0.800 |
| supervised `LinearSVC` (upper bound) | 0.949 | 0.994 | 0.978 | 0.927 | 0.800 |

<sub>Val = 200 held-out synthetic tasks; OOD = the 5 tasks above. One seed per row; the full model reproduces `exp10` (0.942 OOD AUC). Script: [`instant_svm/baselines.py`](instant_svm/baselines.py); raw results in `results/cmp_*.json`.</sub>

Training end-to-end on classification outcomes beats regressing onto SVM weights. Fine-tuning the prompt encoder is the largest single gain. Write a Classifier still rejects unseen hard negatives best, because its weights sit closest to the supervised SVM (cosine 0.68 vs our 0.54), but it pays for that in recall.

**Findings**

1. **Linear is enough.** On frozen `e5` embeddings, a single hyperplane matches an RBF-kernel SVM: 0.927 vs 0.933 F1. The task reduces to finding the right $(w, b)$.
2. **The prompt is the wrong direction.** $\cos(w^\star, \varphi(p))$ is only +0.11 to +0.24. Naive cosine trails a linear SVM by 12–20 F1 points, even with an oracle threshold. The hypernet learns a rotation; the generated $w$ reaches cosine 0.54 with $w^\star$.
3. **Adversarial synthetic tasks are the unlock.** Training on public intent datasets alone gives 0.729 OOD AUC. Training on 2k synthetic tasks with hard negatives gives 0.947.
4. **The residual prior beats scale.** `e5-base` with the residual skip (0.947 AUC) outperforms the 3× larger `e5-large` without it (0.922).
5. **Cone-centering moves the operating point, not the ranking.** With a fine-tuned encoder (3 seeds), it raises OOD F1 at $t = 0$ from 0.737 ± 0.025 to 0.814 ± 0.009 at unchanged AUC (0.940 vs 0.937). It does this by recovering recall and gives up some hard-negative rejection (0.912 → 0.803). With a frozen encoder it has no effect.
6. **More and harder tasks still pay off.** Moving from 2k `gpt-4o-mini` tasks to 8.9k `gpt-6-luna` tasks, with the recipe otherwise unchanged and 2,000 steps instead of 800, raises OOD AUC from 0.942 to 0.967 and F1 at $t = 0$ from 0.839 to 0.908. The generator, the data scale and the step count all changed together, so this experiment can't attribute the gain among them.
7. **Templated descriptions make the model brittle to phrasing.** Trained only on "Detect when …"-style descriptions, the model collapses to near-chance (AUC 0.53) on `positive: … / negative: …` specs. Training on 15 varied descriptions per task makes rephrasing almost free on held-out tasks (−0.006 AUC), at a small cost on template-style and negated prompts.

<details>
<summary><b>Full ablation (exp1–exp10)</b></summary>

| Run | Data | Recipe | Val F1 / AUC | OOD AUC | OOD F1 @ t=0 | HN acc |
|---|---|---|---:|---:|---:|---:|
| baseline | — | NaiveCos | 0.515 / 0.869 | 0.872 | 0.615 | 0.000 |
| `exp1` | 245 public | residual | 0.753 / 0.935 | 0.729 | 0.568 | 0.448 |
| `exp2` | 1k synth | residual + distill | 0.925 / 0.990 | 0.945 | 0.816 | 0.928 |
| `exp3` | 2k synth | wide head | 0.933 / 0.990 | 0.947 | 0.791 | 0.880 |
| `exp4` | 2k synth + 15% public | wide head | 0.937 / 0.990 | 0.946 | 0.669 | 0.928 |
| `exp5` | 2k synth + 15% public | `e5-large`, no residual | 0.937 / 0.989 | 0.922 | 0.773 | 0.704 |
| `exp6` | 2k synth | bottleneck + distill | 0.929 / 0.987 | 0.945 | 0.741 | 0.904 |
| `exp8` | 2k synth | + cone-centering | 0.937 / 0.989 | 0.939 | 0.780 | 0.880 |
| `exp9` | 2k synth + 10% public | + cone-centering | 0.940 / 0.989 | 0.926 | 0.774 | 0.792 |
| `exp10` (v1) | 2k synth + 5% public | + cone-centering, 800 steps | 0.928 / 0.986 | 0.942 | 0.839 | 0.792 |
| `exp12` | 8.9k v2 synth + 5% public, templated descriptions | `exp10` recipe, 2,000 steps | 0.904 / 0.980* | 0.967 | 0.908 | 0.840 |
| **`exp11` (v2)** | **8.9k v2 synth + 5% public, 15 varied descriptions** | **`exp10` recipe, 2,000 steps** | **0.904 / 0.980*** | **0.965** | **0.896** | **0.824** |
| oracle | supervised | `LinearSVC` | 0.953 / 0.994 | 0.978 | 0.927 | 0.800 |

<sub>\* v2 runs are validated on 890 held-out v2 tasks, which are harder than the v1 validation tasks, so their validation scores aren't comparable with earlier rows. OOD columns are comparable throughout.</sub>

Raw logs are in [`results/`](results/).
</details>

<details>
<summary><b>Embedder separability ceiling (5 tasks, 5-fold CV)</b></summary>

| Embedder | Dim | CPU txt/s | NaiveCos F1 | 16-shot SVM | Full SVM | RBF SVM | $\cos(w^\star, \varphi(p))$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`e5-base-v2`** | 768 | 89 | 0.812 | 0.881 | **0.927** | 0.933 | +0.11 |
| `all-mpnet-base-v2` | 768 | 87 | 0.707 | 0.845 | 0.908 | 0.908 | +0.12 |
| `bge-small-en-v1.5` | 384 | 298 | 0.769 | 0.864 | 0.898 | 0.901 | +0.15 |
| `bge-base-en-v1.5` | 768 | 73 | 0.793 | 0.883 | 0.895 | 0.910 | +0.18 |
| `modernbert-embed-base` | 768 | 57 | 0.793 | 0.787 | 0.864 | 0.867 | +0.24 |
| `all-MiniLM-L6-v2` | 384 | 513 | 0.664 | 0.765 | 0.838 | 0.827 | +0.17 |

</details>

**Polarity follows the prompt**, including negation:

```
"Detect when a piece of text is happy"        ‖w‖=20.4  b=+0.57
  +2.24  I just got the job offer and I can't stop smiling!
  -0.81  Oh fantastic, my flight just got delayed another four hours.
  -1.94  I'm really not happy with how this turned out.

"Detect when a piece of text is NOT happy"    ‖w‖=19.0  b=+1.33
  +2.05  I'm really not happy with how this turned out.
  +0.22  Oh fantastic, my flight just got delayed another four hours.
  -0.39  I just got the job offer and I can't stop smiling!
```

Negation is the weakest part of v2. The negated SVM flips correctly here, sarcasm included, but it under-scores sad or angry texts that don't say "not happy" (see [EXAMPLES.md §2](EXAMPLES.md)).

More examples: [EXAMPLES.md](EXAMPLES.md) shows 12 detectors with v2, including phishing, sarcasm, credential leaks and buying intent: 80/96 correct at $t = 0$, 0.930 mean AUC (v1: 74/96, 0.897).

---

## Usage

Pretrained weights: see the [model card](https://huggingface.co/willalexm/instant-svm) for loading v5 or earlier versions from the Hub in Python. The CLI tools below take a local checkpoint from `instant_svm.train`.

```bash
uv sync

# compile + apply an SVM (any phrasing works)
uv run python -m instant_svm.demo --checkpoint checkpoints/instant_svm_v2.pt \
  --description "meeting scheduling / rescheduling" \
  --texts "Are you free for a quick sync tomorrow?" "The meeting went really well." \
  --save-svm checkpoints/meeting_svm.json

# stress test + latency
uv run python -m instant_svm.eval_stress --checkpoint checkpoints/instant_svm_v2.pt --device cpu

# phrasing robustness (canonical vs rephrased descriptions)
uv run python -m instant_svm.eval_phrasing --checkpoint checkpoints/instant_svm_v2.pt
```

<details>
<summary><b>Reproduce v2: data → train (~22 min on an RTX 2060 SUPER)</b></summary>

The quickest route uses the published data:

```bash
uv run python -c "from datasets import load_dataset; \
  load_dataset('willalexm/instant-svm-tasks', 'gated', split='train').to_json('data/synthetic_gated_v2_final.jsonl')"
```

Or regenerate it yourself (roughly $6 of `gpt-6-luna` for generation, estimated from a pilot, plus about $2.60 for description rewrites):

```bash
export OPENAI_API_KEY=...
uv run python -u -m instant_svm.data_gen --output data/synthetic_raw_v2.jsonl \
  --num-tasks 10000 --workers 30 --skip-quality-gate
uv run python -u -m instant_svm.data_gen --gate-input data/synthetic_raw_v2.jsonl \
  --output data/synthetic_gated_v2.jsonl --embed-model intfloat/e5-base-v2 --device cuda
uv run python -m instant_svm.eval_phrasing --generate --gated data/synthetic_gated_v2.jsonl  # picks the 200 held-out tasks
uv run python -u -m instant_svm.augment_descriptions \
  --input data/synthetic_gated_v2.jsonl --output data/synthetic_gated_v2_desc.jsonl
# then mark the held-out tasks (heldout_phrasing_eval=true) and merge, as in the published `gated` config
```

Train. Tasks flagged `heldout_phrasing_eval` are excluded automatically:

```bash
uv run python -m instant_svm.train --embed-model intfloat/e5-base-v2 \
  --synthetic-jsonl data/synthetic_gated_v2_final.jsonl --max-per-class 80 --synthetic-weight 0.95 \
  --cone-center --hidden-mult 0 --dropout 0.20 --delta-reg 0.02 --l2-weight 2e-3 \
  --distill-weight 0.08 --n-pos 14 --n-hneg 5 --n-eneg 9 --lr 3e-4 --backbone-lr 2e-5 \
  --trainable-layers -1 --steps 2000 --batch-size 32 --eval-every 250 --device cuda \
  --augmentation legacy --run-name instant_svm_v2
```

v1 (`exp10`) used the same command on the 2k `gpt-4o-mini` data with `--steps 800 --eval-every 200` (about 52 s on an RTX 3090).
</details>

```
instant_svm/model.py             hypernet, residual + cone-centering, SVM loss, GeneratedSVM
instant_svm/train.py             function-space training, compositional augmentation
instant_svm/data_gen.py          synthetic tasks + hard negatives, GPU quality gate
instant_svm/augment_descriptions.py  rewrite task descriptions into varied styles
instant_svm/eval_phrasing.py     phrasing-robustness eval (canonical vs rephrased)
instant_svm/showcase.py          regenerate EXAMPLES.md from a checkpoint
instant_svm/bench.py             shared benchmark: OOD-5, OOD-40, held-out, val
instant_svm/cross_encoder.py     cross-encoder baseline (description + text together)
instant_svm/weight_flow.py       flow matching / regression over SVM weights
instant_svm/gpu.py               per-process GPU memory cap (INSTANT_SVM_GPU_FRACTION)
instant_svm/datasets_builder.py  public + synthetic loaders, embedding cache
evals/                           hand-written OOD phrasings, held-out phrasing set, OOD-40
benchmark_separability.py        embedder separability ceiling
docs/                            paper, figures (python docs/figures.py)
```
