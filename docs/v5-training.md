# V5 training and calibration splits

[The v5 training script](../experiments/v5_train.py) compares the effect of restoring v2 examples to the v3/v4 mixture and the effect of learning a ranking objective without an intercept. Every run starts from the same released v2 checkpoint. A longer run restarts with its own learning-rate schedule.

| Mode | V2 draws | V3 draws | V4 draws | Training objective | Example checkpoint |
|---|---:|---:|---:|---|---|
| `mix` | 20% | 55% | 25% | Class-balanced BCE and squared hinge | `v5_mix0800.safetensors` |
| `rank` | 20% | 55% | 25% | Pairwise logistic ranking | `v5_rank0800.safetensors` |
| `v3v4` | 0% | 75% | 25% | Class-balanced BCE and squared hinge | `v5_v3v40800.safetensors` |

Each batch slot draws its source independently with the probabilities above and then samples a rule uniformly from that pool. The [shared training loop](../experiments/v3_train.py) uses seed 42 and a batch of 96 rules. Each rule draws one wording and ten examples from each class with replacement. All modes retain weight and residual penalties. Ranking compares each sampled positive to each sampled negative, giving 100 score gaps per rule. A common intercept cancels in each gap. Ranking therefore gives no direct supervision for where to place the decision threshold. Check ranking quality and thresholded decisions separately.

## Held-out rows

| Source | Input after initial exclusions | Available for gradient updates | Additional calibration rules |
|---|---:|---:|---:|
| V2 gated, after excluding 200 phrasing tasks | 8,900 | 8,010 | 512 of the 890 originally reserved validation rules |
| V3 family pool, after excluding 32 genres | 74,288 | 66,864 | None. Evaluation also uses the existing 2,048 v3 calibration rules. |
| V4 independent rules | 25,439 | 24,415 | 512, separate from the 512 existing development rules |

The original [v2 loader](../instant_svm/datasets_builder.py) shuffled the non-phrasing rows with Python's `random.Random(42)` and reserved the first tenth. Replaying that shuffle on the pinned gated shard reproduces all 300 sorted validation task names retained in the [archived v2 benchmark](../results/bench_hypernet_v2.json). The remaining 590 follow from replaying the same split. These validation rules were used in original v2 checkpoint selection. They were excluded from v2 training updates and are again excluded from v5 updates. This makes the extra v2 calibration sample useful for fitting a decision rule but unsuitable as an independent test set.

The [v4 development split](v4-training.md#split-and-controls) is unchanged. After reserving those tasks, the sampler draws the two additional calibration sets in sequence with NumPy seed 42. It accepts only tasks whose canonical description and labelled passages are unique across the v2 and v4 inputs and the v3 training rules after case folding and removal of punctuation, underscores and spaces. The filter does not guarantee that related concepts or alternative wordings are absent from training.

The trainer records the v4 development rows in `data/v4_dev.jsonl` and additional calibration rows in `data/v5_cal.jsonl`. Each additional row has one unique family ID, prefixed with `v2-` or `v4-`, and a `source` field. The split manifest at `data/v5_splits.json` records the source file hashes, seed and zero-based row positions. A repeated launch verifies these shared files without rewriting them.

## Running the sweep

Run from the repository root on a CUDA worker with the project dependencies. The pinned public datasets and v2 checkpoint suffice. No paid generation calls are needed.

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python -u -m experiments.v3_prepare
python -u -m experiments.v4_prepare
python -u -m experiments.v5_train --prepare-only

# Build the two missing caches once before launching concurrent training processes.
python -u -m experiments.v4_train --cache-v3-only
python - <<'PY'
from experiments.v3_train import CK, dataset, rows
path = CK / "v5_legacy.npz"
if not path.exists():
    dataset(rows("data/legacy.jsonl"), path)
PY

python -u -m experiments.v5_train --mode mix --steps 800 1600 3200 6400
python -u -m experiments.v5_train --mode rank --steps 800 1600 3200 6400
python -u -m experiments.v5_train --mode v3v4 --steps 800 1600 3200 6400
```

The commands show all supported comparisons. Restrict the step list to run a subset. For a single worker, explicit cache creation is optional. The first training run fills missing caches. Before concurrent launches prepare the splits and caches once and assign distinct checkpoint names to each worker.

The legacy cache retains original offsets for all 8,900 rules, the v3 cache holds distinct training passages and the v4 cache preserves all gated passage offsets. Training builds an index table containing only eligible rows. Held-out rows remain unreachable by the sampler even though the same device allocation stores their frozen embeddings. Checkpoint JSON files record the source, split, vector and initial weight hashes, training pool sizes, proportions, objective, seed and update count. Matching completed checkpoints are skipped. `--force` replaces the requested model outputs but leaves protected split files unchanged.

[Offline tests](../tests/test_v5_train.py) exercise split exclusion, cache alignment across gaps, mode parameters and repeat launches. The CLI smoke test substitutes the training loop. It does not assess model performance.
