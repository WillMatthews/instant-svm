# instant-svm

**Natural language in, linear SVM out.** One forward pass compiles a task description into a calibrated hyperplane $(w, b) \in \mathbb{R}^{769}$ over frozen `e5-base-v2` embeddings. After that, scoring needs no LLM, only a dot product.

<p align="center"><img src="docs/pipeline.svg" alt="Compile once, score forever" width="100%"></p>

| zero-shot OOD AUC | of supervised oracle | compile an SVM | score 10k texts | train from scratch |
|:---:|:---:|:---:|:---:|:---:|
| **0.942** | **96%** | **7.6 ms** | **4 ms** | **52 s** |

<sub>One RTX 3090. OOD = 5 hand-built tasks with adversarial hard negatives, never seen in training. Threshold fixed at 0, no per-task calibration.</sub>

```python
svm  = hypernet.generate_svm("Detect when a piece of text is happy")
pred = np.sign(svm.w @ embed(texts).T + svm.b)      # 769 floats, no LLM
```

📄 **[Paper (PDF)](docs/paper/instant_svm.pdf)** · 🤗 **[Weights on Hugging Face](https://huggingface.co/willalexm/instant-svm)** · 🗂️ **[Dataset on Hugging Face](https://huggingface.co/datasets/willalexm/instant-svm-tasks)** · 🧪 **[12 live zero-shot detectors](EXAMPLES.md)**

---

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

**Data.** There are 2,000 synthetic binary tasks across 36 domains and pragmatic axes, with 12k prompt paraphrases and 89.7k examples. Each task includes LLM-written *adversarial hard negatives*: near-misses that share surface form but not intent. A 5-fold `LinearSVC` quality gate keeps 1,996 of them (mean CV F1 0.975). The data has no sentence overlap with the OOD suite.

---

## Results

**Zero-shot on 5 unseen tasks** (`exp10`, $t = 0$):

| Task | NaiveCos AUC | **instant-svm AUC** | Oracle AUC | F1 | Hard-neg acc |
|---|---:|---:|---:|---:|---:|
| `happy` | 0.828 | **0.994** | 0.984 | 0.940 | 88% |
| `meeting_logistics` | 0.898 | **0.932** | 0.974 | 0.874 | 68% |
| `action_request` | 0.903 | **0.960** | 0.971 | 0.794 | 96% |
| `bug_report` | 0.867 | **0.853** | 0.976 | 0.701 | 60% |
| `urgency` | 0.865 | **0.971** | 0.987 | 0.886 | 84% |
| **mean** | 0.872 | **0.942** | 0.978 | **0.839** | **79%** |

*NaiveCos* scores by $\cos(\varphi(x), \varphi(p))$, the obvious baseline. The *oracle* is a `LinearSVC` trained with 5-fold supervision on the test task itself. On `happy`, the zero-shot model beats the oracle.

**Against prior work.** "Predict a classifier from its description" is an old idea: [Write a Classifier](https://openaccess.thecvf.com/content_iccv_2013/papers/Elhoseiny_Write_a_Classifier_2013_ICCV_paper.pdf) (Elhoseiny et al., 2013) and [Ba et al. (2015)](https://arxiv.org/abs/1506.00511) did it for images. Below, both are re-implemented on the same data, embedder and evaluation, followed by our additions one at a time:

| Method | Val F1 | Val AUC | OOD AUC | OOD F1 @ t=0 | OOD HN acc |
|---|---:|---:|---:|---:|---:|
| NaiveCos | 0.516 | 0.858 | 0.872 | 0.615 | 0.000 |
| Write a Classifier: ridge from $\varphi(p)$ to supervised $(w^\star, b^\star)$ | 0.774 | 0.944 | 0.896 | 0.641 | **0.872** |
| Ba et al.-style: frozen encoder, MLP → $(w, b)$, trained end-to-end | 0.838 | 0.959 | 0.908 | 0.809 | 0.560 |
| + residual direction prior | 0.863 | 0.968 | 0.921 | 0.815 | 0.624 |
| + cone-centering | 0.861 | 0.972 | 0.920 | 0.808 | 0.568 |
| **+ fine-tuned prompt encoder (full model)** | **0.929** | **0.989** | **0.943** | **0.825** | 0.800 |
| supervised `LinearSVC` (upper bound) | 0.949 | 0.994 | 0.978 | 0.927 | 0.800 |

<sub>Val = 200 held-out synthetic tasks; OOD = the 5 tasks above. One seed per row; the full model reproduces `exp10` (0.942 OOD AUC). Script: [`instant_svm/baselines.py`](instant_svm/baselines.py); raw results in `results/cmp_*.json`.</sub>

Training end-to-end on classification outcomes beats regressing onto SVM weights. Fine-tuning the prompt encoder is the largest single gain. Write a Classifier still rejects unseen hard negatives best, because its weights sit closest to the supervised SVM (cosine 0.68 vs our 0.54), but it pays for that in recall.

**Findings**

1. **Linear is enough.** On frozen `e5` embeddings, a single hyperplane matches an RBF-kernel SVM: 0.927 vs 0.933 F1. The task reduces to finding the right $(w, b)$.
2. **The prompt is the wrong direction.** $\cos(w^\star, \varphi(p))$ is only +0.11 to +0.24. Naive cosine trails a linear SVM by 12–20 F1 points, even with an oracle threshold. The hypernet learns a rotation; the generated $w$ reaches cosine 0.54 with $w^\star$.
3. **Adversarial synthetic tasks are the unlock.** Training on public intent datasets alone gives 0.729 OOD AUC. Training on 2k synthetic tasks with hard negatives gives 0.947.
4. **The residual prior beats scale.** `e5-base` with the residual skip (0.947 AUC) outperforms the 3× larger `e5-large` without it (0.922).
5. **Cone-centering moves the operating point, not the ranking.** With a fine-tuned encoder (3 seeds), it raises OOD F1 at $t = 0$ from 0.737 ± 0.025 to 0.814 ± 0.009 at unchanged AUC (0.940 vs 0.937). It does this by recovering recall and gives up some hard-negative rejection (0.912 → 0.803). With a frozen encoder it has no effect.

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
| **`exp10`** | **2k synth + 5% public** | **+ cone-centering, 800 steps** | **0.928 / 0.986** | **0.942** | **0.839** | **0.792** |
| oracle | supervised | `LinearSVC` | 0.953 / 0.994 | 0.978 | 0.927 | 0.800 |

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
"Detect when a piece of text is happy"        ‖w‖=20.3  b=-2.04
  +3.16  I just got the job offer and I can't stop smiling!
  -0.80  Oh fantastic, my flight just got delayed another four hours.
  -3.68  I'm really not happy with how this turned out.

"Detect when a piece of text is NOT happy"    ‖w‖=17.7  b=-1.48
  +2.64  I'm really not happy with how this turned out.
  -1.56  I just got the job offer and I can't stop smiling!
```

More examples: [EXAMPLES.md](EXAMPLES.md) shows 12 detectors, including phishing, sarcasm, credential leaks and buying intent, with 0.897 mean AUC and six at 1.000.

---

## Usage

```bash
uv sync

# compile + apply an SVM
uv run python -m instant_svm.demo --checkpoint checkpoints/instant_svm_best.pt \
  --description "Detect when a piece of text is arranging or rescheduling a meeting" \
  --texts "Are you free for a quick sync tomorrow?" "The meeting went really well." \
  --save-svm checkpoints/meeting_svm.json

# stress test + latency
uv run python -m instant_svm.eval_stress --checkpoint checkpoints/instant_svm_best.pt --device cpu
```

<details>
<summary><b>Reproduce: generate data → gate → train (~52 s on a 3090)</b></summary>

```bash
export OPENAI_API_KEY=...
uv run python -m instant_svm.data_gen --output data/synthetic_raw.jsonl \
  --llm-model gpt-6-luna --num-tasks 2000 --workers 30 --skip-quality-gate

uv run python -m instant_svm.data_gen --gate-input data/synthetic_raw.jsonl \
  --output data/synthetic_gated_2k.jsonl --embed-model intfloat/e5-base-v2 --device cuda

uv run python -m instant_svm.train --embed-model intfloat/e5-base-v2 \
  --synthetic-jsonl data/synthetic_gated_2k.jsonl --max-per-class 80 --synthetic-weight 0.95 \
  --cone-center --hidden-mult 0 --dropout 0.20 --delta-reg 0.02 --l2-weight 2e-3 \
  --distill-weight 0.08 --n-pos 14 --n-hneg 5 --n-eneg 9 --lr 3e-4 --backbone-lr 2e-5 \
  --trainable-layers -1 --steps 800 --batch-size 32 --eval-every 200 --device cuda
```
</details>

```
instant_svm/model.py             hypernet, residual + cone-centering, SVM loss, GeneratedSVM
instant_svm/train.py             function-space training, compositional augmentation
instant_svm/data_gen.py          synthetic tasks + hard negatives, GPU quality gate
instant_svm/datasets_builder.py  public + synthetic loaders, embedding cache
benchmark_separability.py        embedder separability ceiling
docs/                            paper, figures (python docs/figures.py)
```
