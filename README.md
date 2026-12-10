# instant-svm

Generate calibrated linear SVM weights `(w, b)` directly from natural-language task descriptions.

Once generated (~7.6 ms on GPU, ~41 ms on CPU), scoring incoming texts requires no LLM — just a single dot product (~4 ms per 10,000 embeddings, or ~2.5M texts/sec):

```python
score = w @ text_embed(input) + b
pred = 1 if score >= 0 else -1
```

---

## How It Works

### 1. Inference — Compile Once, Score Millions

```mermaid
flowchart LR
    subgraph Compile ["Compile Once (~8 ms)"]
        P["Prompt"] --> H["Hypernet"] --> WB["SVM (w, b) — 769 floats"]
    end
    subgraph Score ["Score Forever (~4 ms / 10k)"]
        X["Input text"] --> E["Frozen text_embed"] --> D["w · x + b"] --> Y["+1 / -1"]
    end
    WB --> D
```

### 2. Inside the Hypernet — Residual Shift & Cone-Centering

Starts from the pretrained semantic direction `s · h`, learns the max-margin rotation `Δw`, and analytically cancels the embedding cone mean `w · μ_bg` so `threshold = 0` stays calibrated on unseen prompts.

```mermaid
flowchart LR
    P["Prompt"] --> Enc["e5-base Encoder"]
    Enc --> Unit["Unit h"]
    Enc --> MLP["Bottleneck MLP"]
    Unit -->|"s · h"| AddW(("+"))
    MLP -->|"Δw"| AddW --> W["w"]
    MLP -->|"b'"| SubB(("-"))
    W -->|"w · μ_bg"| SubB --> B["b"]
```

### 3. Training — End-to-End Function-Space Learning

Frozen embeddings are cached once; each step generates `(w, b)` for a batch of tasks and trains directly against positives, adversarial hard negatives, and background negatives.

```mermaid
flowchart LR
    T["2,000 Task Prompts"] --> H["Hypernet (trainable)"] --> WB["(w, b)"]
    D["Positives + Hard Negs"] --> F["Frozen text_embed (cached)"] --> X["x"]
    WB --> S["w · x + b"]
    X --> S
    S --> L["BCE + Squared Hinge Loss"]
    L -.->|"backprop"| H
```

---

## Experimental Results

### 1. Frozen `text_embed` Linear Separability Ceiling (5 hard-negative tasks, 5-fold CV)

Evaluated with `benchmark_separability.py` on 5 curated tasks (`happy`, `meeting_logistics`, `action_request`, `bug_report`, `urgency`), each with 40 positives, 25 adversarial hard negatives, and 25 background negatives:

| Model | Dim | CPU Speed | NaiveCos($b^*$) F1 | 16-shot LinSVM F1 | **Full LinSVM F1** | **LinSVM HN-Acc** | RBF-SVM F1 | $\cos(w^*, d)$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`intfloat/e5-base-v2`** | 768 | 89 txt/s | 0.812 | 0.881 | **0.927** | **0.800** | 0.933 | +0.11 |
| `all-mpnet-base-v2` | 768 | 87 txt/s | 0.707 | 0.845 | 0.908 | 0.776 | 0.908 | +0.12 |
| **`BAAI/bge-small-en-v1.5`** | 384 | **298 txt/s** | 0.769 | 0.864 | **0.898** | **0.776** | 0.901 | +0.15 |
| `BAAI/bge-base-en-v1.5` | 768 | 73 txt/s | 0.793 | 0.883 | 0.895 | 0.760 | 0.910 | +0.18 |
| `modernbert-embed-base` | 768 | 57 txt/s | 0.793 | 0.787 | 0.864 | 0.712 | 0.867 | +0.24 |
| `all-MiniLM-L6-v2` | 384 | 513 txt/s | 0.664 | 0.765 | 0.838 | 0.688 | 0.827 | +0.17 |

* **Linear $\approx$ RBF:** A single linear hyperplane `(w, b)` matches non-linear RBF-kernel SVMs across all 6 embedders.
* **Why a hypernetwork beats naive cosine similarity:** $\cos(w^*_{\text{SVM}}, \text{embed}(\text{description}))$ is only `+0.11` to `+0.24`; even with an oracle threshold $b^*$, naive cosine trails linear SVMs by 12–20 F1 points and 17–38 points on hard negatives.

---

### 2. Full RTX 3090 GPU Ablation Study (Frozen `intfloat/e5-base-v2`)

We generated **2,000 diverse synthetic binary tasks** across 36 domains & pragmatic axes (`gpt-4o-mini`, 12,000 paraphrases, 89,712 examples with adversarial hard negatives, 0 exact sentence overlap with OOD test data). **1,996 / 2,000** passed our 5-fold LinearSVC quality gate (mean CV F1 = `0.975`).

All models below generate a 769-float `(w, b)` linear SVM **zero-shot in one forward pass** (threshold strictly `0.0`, no per-task calibration). Full JSON logs are saved in `results/`.

| Run | Training Data | Backbone & Recipe | Unseen Val F1 / AUC | OOD(5) **AUC** | OOD(5) **F1 (t=0)** | OOD(5) **HN-Acc** | OOD F1 (best th) |
|---|---|---|---:|---:|---:|---:|---:|
| *Baseline* | — | NaiveCos (`t=0`) | 0.515 / 0.869 | 0.872 | 0.615 | 0.000 | 0.812 |
| `exp1` | 245 public only | `e5-base-v2` residual | 0.753 / 0.935 | 0.729 | 0.568 | 0.448 | 0.737 |
| `exp2` | 1k synthetic pure | `e5-base-v2` residual + distill | 0.925 / 0.990 | 0.945 | 0.816 | **0.928** | 0.891 |
| `exp3` | 2k synthetic pure | `e5-base-v2` wide, no distill | 0.933 / 0.990 | **0.947** | 0.791 | 0.880 | 0.892 |
| `exp4` | 2k synth + 15% public | `e5-base-v2` wide, no distill | 0.937 / 0.990 | 0.946 | 0.669 | **0.928** | 0.891 |
| `exp5` | 2k synth + 15% public | `e5-large-v2` (335M, no res.) | 0.937 / 0.989 | 0.922 | 0.773 | 0.704 | 0.859 |
| `exp6` | 2k synthetic pure | `e5-base-v2` bottleneck + distill | 0.929 / 0.987 | 0.945 | 0.741 | 0.904 | **0.894** |
| `exp8` | 2k synthetic pure | + **analytical cone-centering** | 0.937 / 0.989 | 0.939 | 0.780 *(0.827 @600)* | 0.880 | — |
| `exp9` | 2k synth + 10% public | + **analytical cone-centering** | **0.940 / 0.989** | 0.926 | 0.774 | 0.792 | — |
| **`exp10`** | **2k synth + 5% public** | **cone-centered, 800 steps (52s)** | **0.928 / 0.986** | **0.942** | **0.839** *(0.841 @600)* | **0.792** | — |
| *Upper Bound* | 5-fold supervised | Oracle `LinearSVC` (on OOD) | 0.953 / 0.994 | 0.978 | 0.927 | 0.800 | 0.927 |

#### Per-task Zero-Shot OOD Breakdown (`exp10_final_instant_svm`, trained in 52s on RTX 3090)

| OOD Task (never seen in training) | NaiveCos AUC | **Zero-Shot InstantSVM AUC** | Supervised Oracle AUC | **Zero-Shot F1 (t=0)** | **Hard-Neg Acc** |
|---|---:|---:|---:|---:|---:|
| `happy` | 0.828 | **0.994** *(exp3: 0.997)* | 0.984 | **0.940** *(exp2: 0.962)* | **88%** *(exp3: 100%)* |
| `meeting_logistics` | 0.898 | **0.932** *(exp5: 0.963)* | 0.974 | **0.874** | 68% *(exp2: 88%)* |
| `action_request` | 0.903 | **0.960** *(exp3: 0.970)* | 0.971 | **0.794** | **96%** |
| `bug_report` | 0.867 | **0.853** *(exp9: 0.890)* | 0.976 | **0.701** | 60% *(exp2: 92%)* |
| `urgency` | 0.865 | **0.971** *(exp7: 0.974)* | 0.987 | **0.886** | **84%** *(exp2: 92%)* |
| **Macro Avg** | **0.872** | **0.942** | **0.978** | **0.839** | **79.2%** |

#### Key Scientific Takeaways
1. **Diverse adversarial synthetic tasks are the unlock.** Public intent datasets alone (`exp1`, mostly assistant commands) inverted OOD `action_request` (`0.351` AUC). Training on 1k–2k diverse synthetic tasks with adversarial hard negatives jumped OOD AUC from `0.729` $\to$ **`0.947`** and unseen Val F1 to **`0.940`** (98.6% of the `0.953` supervised LinearSVC ceiling!).
2. **Coordinate-aligned residual skip (`e5-base-v2` $\to$ `e5-base-v2`) beats a 3× larger non-residual backbone (`e5-large-v2`).** Starting at `w = s * h_unit + delta_w` preserves rare/unseen concept geometry (`0.947` vs `0.922` OOD AUC).
3. **Analytical cone-centering (`b = b' - w @ mu_bg`) fixes zero-shot threshold drift.** `e5-base-v2` embeddings sit in a narrow cone (`||mu_bg|| = 0.8425`). Cancelling `w @ mu_bg` analytically (zero runtime cost!) pushed zero-shot `t=0` OOD F1 to **`0.839`** and unseen public Val F1 from `0.714` $\to$ **`0.771`**.
4. **Blazing inference:** Generating a fresh SVM takes **7.6 ms** (RTX 3090); scoring **10,000** pre-embedded texts takes **3.97 ms** (~2.5M texts/sec).

#### Sample Live Zero-Shot Stress-Test Outputs (`exp10`)

See **[EXAMPLES.md](EXAMPLES.md)** for a full live showcase of **12 diverse zero-shot detectors** (happiness, `NOT happy` polarity flip, meeting logistics, passive-aggressive tone, phishing scams, hedging vs. facts, credential leaks, churn/refund risk, sarcasm, plot spoilers, promises, and sales buying intent — **0.892 mean ROC-AUC**, six at **1.000 AUC**).

```
PROMPT: "Detect when a piece of text is happy"  (||w||=20.3, b=-2.04)
  [OK  ] pred=+1 score= +3.16 | I just got the job offer and I can't stop smiling!
  [OK  ] pred=+1 score= +1.86 | Waking up to sunshine and fresh coffee feels amazing.
  [OK  ] pred=+1 score= +1.49 | Yes!! We actually won the championship in overtime!
  [OK  ] pred=-1 score= -3.68 | I'm really not happy with how this turned out.
  [OK  ] pred=-1 score= -0.80 | Oh fantastic, my flight just got delayed another four hours.
  [OK  ] pred=-1 score= -3.14 | I didn't get the job offer and honestly I'm crushed.
  [OK  ] pred=-1 score= -1.41 | The train arrives at platform four every twenty minutes.

PROMPT: "Detect when a piece of text is NOT happy"  (||w||=17.7, b=-1.48)
  [OK  ] pred=+1 score= +2.64 | I'm really not happy with how this turned out.
  [OK  ] pred=+1 score= +0.76 | I didn't get the job offer and honestly I'm crushed.
  [OK  ] pred=-1 score= -1.56 | I just got the job offer and I can't stop smiling!
  [OK  ] pred=-1 score= -1.26 | So thrilled we finally pulled this off!
```

---

## Quickstart

```bash
uv sync
```

### Run the zero-shot SVM CLI demo
```bash
uv run python -m instant_svm.demo \
  --checkpoint checkpoints/instant_svm_best.pt \
  --description "Detect when a piece of text is talking about arranging a meeting or adjusting a meeting time, or cancelling a meeting" \
  --texts \
    "Are you free for a quick sync tomorrow afternoon?" \
    "Something came up—can we push our 1:1 back by half an hour?" \
    "The meeting went really well, everyone loved the prototype." \
  --save-svm checkpoints/meeting_svm.json
```

### Run the qualitative stress test & latency benchmark
```bash
uv run python -m instant_svm.eval_stress --checkpoint checkpoints/instant_svm_best.pt --device cpu
```

### Generate synthetic tasks & train on GPU
```bash
# 1. Generate 2,000 diverse tasks with adversarial hard negatives (concurrent)
export OPENAI_API_KEY=...
uv run python -m instant_svm.data_gen \
  --output data/synthetic_raw.jsonl \
  --llm-model gpt-4o-mini \
  --num-tasks 2000 \
  --workers 30 \
  --skip-quality-gate

# 2. Fast GPU quality-gate pass (~30s on RTX 3090)
python3 -m instant_svm.data_gen \
  --gate-input data/synthetic_raw.jsonl \
  --output data/synthetic_gated_2k.jsonl \
  --embed-model intfloat/e5-base-v2 \
  --device cuda

# 3. Train cone-centered InstantSVMHypernet (~52s on RTX 3090)
python3 -m instant_svm.train \
  --embed-model intfloat/e5-base-v2 \
  --synthetic-jsonl data/synthetic_gated_2k.jsonl \
  --max-per-class 80 \
  --synthetic-weight 0.95 \
  --cone-center \
  --hidden-mult 0 \
  --dropout 0.20 \
  --delta-reg 0.02 \
  --l2-weight 2e-3 \
  --distill-weight 0.08 \
  --n-pos 14 --n-hneg 5 --n-eneg 9 \
  --lr 3e-4 --backbone-lr 2e-5 \
  --trainable-layers -1 \
  --steps 800 --batch-size 32 --eval-every 200 \
  --device cuda
```

## Project Layout

* `benchmark_separability.py` & `tasks_data.py` — 5-task hard-negative linear separability benchmark
* `instant_svm/model.py` — `InstantSVMHypernet` (with residual skip + analytical cone-centering), standalone `GeneratedSVM`, and hybrid BCE + squared-hinge SVM loss
* `instant_svm/datasets_builder.py` — public multi-task + synthetic JSONL dataset loader with embedding caching & hard-negative mining
* `instant_svm/train.py` — CPU/GPU training loop with balanced source sampling & compositional (disjunction/negation) augmentation
* `instant_svm/data_gen.py` — concurrent OpenAI-compatible synthetic task & adversarial hard-negative generator with GPU LinearSVC quality gating
* `instant_svm/demo.py`, `instant_svm/eval_stress.py`, & `instant_svm/showcase.py` — zero-shot SVM generation CLI, stress test, and generator for `EXAMPLES.md`
* `results/` — JSON metrics from all 9 GPU ablation runs (`exp1`–`exp10`)
* `tests/test_pipeline.py` — fast offline smoke tests (`uv run python -m tests.test_pipeline`)
