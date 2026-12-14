---
language: en
base_model: intfloat/e5-base-v2
datasets:
  - willalexm/instant-svm-tasks
pipeline_tag: zero-shot-classification
tags:
  - hypernetwork
  - svm
  - zero-shot-classification
  - sentence-embeddings
  - e5
---

# Instant-SVM v5

Compile an English instruction into a linear classifier over frozen E5-base-v2 passage embeddings. A single hypernetwork pass produces 768 weights and one bias. Reuse the same passage embeddings for many classifiers.

![Pipeline](https://huggingface.co/willalexm/instant-svm/resolve/main/docs/pipeline.svg)

The released weights are **`v5_mix6400`**, trained for general-purpose yes/no classification. Use the original **zero margin** for the reported decisions. The [experiment report](https://github.com/WillMatthews/instant-svm/blob/main/docs/v5.md) compares 12 training runs, including separate pairwise ranking models.

## Run on CPU

Install the [project](https://github.com/WillMatthews/instant-svm) and run the Python example from its root using `uv run python`.

```bash
git clone https://github.com/WillMatthews/instant-svm
cd instant-svm
uv sync
```

```python
import json
from pathlib import Path
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from sentence_transformers import SentenceTransformer
from instant_svm.model import InstantSVMHypernet

root = Path(snapshot_download(
    "willalexm/instant-svm", revision="v5",
    allow_patterns=["config.json", "model.safetensors"],
))
cfg = json.loads((root / "config.json").read_text())
net = InstantSVMHypernet(
    cfg["backbone_model"], cfg["target_dim"], hidden_mult=cfg["hidden_mult"],
    dropout=cfg["dropout"], pooling=cfg["pooling"],
    use_residual_w=cfg["use_residual_w"],
)
net.use_cone_centering = cfg["use_cone_centering"]
net.load_state_dict(load_file(root / "model.safetensors"), strict=True)
svm = net.generate_svm(cfg["desc_prefix"] + "Detect requests for a refund",
                       embed_model=cfg["embed_model"], device="cpu")
embedder = SentenceTransformer(cfg["embed_model"], device="cpu")
texts = ["Can I get my money back?", "When does my order arrive?"]
x = embedder.encode([cfg["text_prefix"] + t for t in texts], normalize_embeddings=True)
scores = svm.score(x)
print(scores, scores > 0)
```

To pin earlier weights, use `revision="v2"` or `revision="v1"`. Keep the query and passage prefixes and normalize passage embeddings. The scores are signed margins. The optional `probability_map` in the v5 configuration applies a sigmoid to `slope * score + intercept`. It was fitted on synthetic tasks and is independent of the zero-margin decision rule.

## Training and evaluation

Training started from [v2](https://huggingface.co/willalexm/instant-svm/tree/v2) and sampled [detector tasks](https://huggingface.co/datasets/willalexm/instant-svm-tasks) at 20% v2, 55% v3 and 25% v4 for 6,400 updates of 96 rules each. The objective combined binary cross-entropy, squared hinge loss and regularization. See the [training splits and commands](https://github.com/WillMatthews/instant-svm/blob/main/docs/v5-training.md).

| Canonical suite | v2 AUC | v5 AUC | v2 F1 | v5 F1 |
|---|---:|---:|---:|---:|
| OOD-40 | .857 | .892 | .745 | .806 |
| OOD-5 | .965 | .974 | .896 | .913 |
| Commons | .718 | .861 | .578 | .676 |
| OpenAssistant | .786 | .845 | .538 | .584 |
| Challenge | .783 | .814 | .761 | .768 |

These means use the first instruction and a fixed zero threshold. The release choice followed inspection of these regression tests. Selection by development AUC alone favored a different, pairwise model. The [full tables](https://github.com/WillMatthews/instant-svm/blob/main/docs/v5-tables.md) include both.

## Limitations

- On reworded OOD-5 instructions, v5 rejected 81.7% of hard negatives versus 88.2% for v2. Both reached 82.4% on the canonical wording.
- Training used synthetic examples with label noise and length biases. Evaluation used one training seed, and the human-written suites have few independent groups. Validate the boundary and probabilities on representative examples before deployment.
- The classifier is linear in the frozen passage space. It can struggle with negation, fine distinctions and rules that require external context. Evaluation covers English.
