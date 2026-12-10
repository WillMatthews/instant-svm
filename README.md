# instant-svm

Generate calibrated linear SVM weights `(w, b)` directly from natural-language task descriptions.

Given a fixed text embedding model `text_embed(input) -> R^d`, `instant-svm` trains a lightweight hypernetwork:

```
description (text) ──► InstantSVMHypernet ──► (w ∈ R^d, b ∈ R)
```

Once generated, inference on incoming texts requires no LLM — just a dot product:

```python
score = w @ text_embed(input) + b
pred = 1 if score >= 0 else -1
```

## Key Findings (Feasibility Benchmarks)

### 1. Frozen `text_embed` Linear Separability (5 hard-negative tasks, 5-fold CV)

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

### 2. CPU Proof-of-Concept (245 public tasks $\to$ 61 strictly unseen zero-shot Val tasks)

Trained for 250 steps (~2 min on CPU) on pre-embedded `intfloat/e5-base-v2` tasks from CLINC-150, Banking77, GoEmotions, MASSIVE, and DBpedia-14 (with compositional disjunction & negation augmentation):

| Method | F1 | ROC-AUC | Hard-Neg Acc |
|---|---:|---:|---:|
| NaiveCos (`t=0`) | 0.500 | 0.800 | 0.000 |
| **InstantSVMHypernet (zero-shot, 2 min CPU)** | **0.724** | **0.926** | **0.830** |
| Oracle LinearSVC (upper bound) | 0.950 | 0.990 | 0.951 |

## Quickstart

```bash
uv sync
```

### Run the frozen embedding separability benchmark
```bash
uv run python benchmark_separability.py --models intfloat/e5-base-v2 BAAI/bge-small-en-v1.5 --show-errors
```

### Train on CPU (proof-of-concept)
```bash
uv run python -m instant_svm.train \
  --embed-model intfloat/e5-base-v2 \
  --max-per-class 50 \
  --steps 250 \
  --trainable-layers 2 \
  --device cpu
```

### Generate synthetic diverse tasks + train on GPU
```bash
# 1. Generate quality-gated synthetic tasks with adversarial hard negatives
export OPENAI_API_KEY=...
# export OPENAI_BASE_URL=http://localhost:8000/v1  # optional for local vLLM/Ollama
uv run python -m instant_svm.data_gen \
  --output data/synthetic_tasks.jsonl \
  --embed-model intfloat/e5-base-v2 \
  --num-tasks 2000

# 2. Train on GPU combining public + synthetic tasks
uv run python -m instant_svm.train \
  --embed-model intfloat/e5-base-v2 \
  --synthetic-jsonl data/synthetic_tasks.jsonl \
  --trainable-layers -1 \
  --steps 3000 \
  --batch-size 32 \
  --device cuda
```

### Run zero-shot SVM generation CLI demo
```bash
uv run python -m instant_svm.demo \
  --description "Detect when a piece of text expresses happiness, joy, or excitement" \
  --texts \
    "I just got the job offer and I can't stop smiling!" \
    "I'm really not happy with how this turned out." \
    "The train arrives at platform four." \
  --save-svm checkpoints/happy_svm.json
```

## Project Layout

* `benchmark_separability.py` & `tasks_data.py` — 5-task hard-negative linear separability benchmark
* `instant_svm/model.py` — `InstantSVMHypernet`, standalone `GeneratedSVM`, and hybrid BCE + squared-hinge SVM loss
* `instant_svm/datasets_builder.py` — public multi-task + synthetic JSONL dataset loader with embedding caching & hard-negative mining
* `instant_svm/train.py` — CPU/GPU training loop with compositional (disjunction/negation) task augmentation
* `instant_svm/data_gen.py` — OpenAI-compatible synthetic task & hard-negative data engine with LinearSVC quality gating
* `instant_svm/demo.py` — CLI to generate `(w, b)` weights and score texts
