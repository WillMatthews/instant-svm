# V4 mixture and size experiments

[The sweep](../experiments/v4_train.py) asks two separate questions. How often should a student see a standalone v4 rule instead of a v3 family rule? At a fixed number of training updates, how much does the number of available v4 rules matter?

| Checkpoint stems | Probability that each batch slot uses v4 | Available v4 training tasks |
|---|---:|---|
| `v4_legacy` | 0% | None, uses only original v2 training tasks |
| `v4_matched` | 100% | Tasks with some overlap in word counts across classes, using balanced subsets |
| `v4_specific`, `v4_general` | 100% | First 5,000 genre-specific or cross-genre rules, respectively |
| `v4_mix000` | 0% | None |
| `v4_mix025`, `v4_mix050`, `v4_mix075`, `v4_mix090` | 25%, 50%, 75%, 90% respectively | All |
| `v4_mix100` | 100% | All |
| `v4_size2000`, `v4_size5000`, `v4_size10000`, `v4_size20000`, `v4_size40000` | 100% | First 2k, 5k, 10k, 20k, 40k respectively, when available |

Mixture percentages are independent sampling probabilities. Batch counts can fluctuate. The smaller sets are nested prefixes in ascending order of the SHA-256 digest of the UTF-8 task ID after filtering and development exclusion. A size run is skipped when there are too few training tasks. Changing the pool size can change genre coverage and how often a rule repeats. All runs sample with replacement, so making a task available does not guarantee that training sees it.

## Split and controls

V3 uses the [original family split](v3-experiments.md#evaluation-protocol), excluding development, calibration and held-out genres. The v4 input is the final reviewed snapshot passing the [E5 quality gate](../experiments/v4_gate.py). A seed-42 permutation reserves 3% of passing tasks, rounded to the nearest integer with a minimum of one and a cap of 512. A candidate is eligible for development only when its canonical description and labelled passages do not overlap another v4 task or any v3 training rule after case folding and removal of non-alphanumeric characters. This may favour less repetitive tasks. It cannot rule out semantic overlap.

Every run uses this same `data/v4_dev.jsonl` split. The evaluator treats each v4 rule as its own group. The training index table explicitly excludes every development row while preserving the original passage offsets. Smaller-size experiments truncate only the training list.

Each student starts from released v2 and uses [v3's fine-tuning loop](../experiments/v3_train.py) with seed 42. There are 800 AdamW steps of 96 rules each, for 76,800 rule draws per model. Each draw selects one description and ten positive and ten hard-negative passages with replacement. The objective combines class-balanced binary cross-entropy and squared hinge loss with weight and residual penalties. These runs omit teacher distillation and retain the v2 background mean. All checkpoints are single classifiers in the same frozen E5-base-v2 space. Each run saves its final step. See [evaluation](v4-evaluation.md) for selection and calibration.

## Running on a CUDA worker

Run from the repository root with the project dependencies. The first step downloads the pinned v3 data and v2 weights. To reuse existing preparation, check for `data/pool.jsonl` and `checkpoints/v2.pt`. The public release contains the passing tasks. The preparation step verifies the shard checksum, rebuilds the original JSONL and checks development membership. It re-embeds the passages, so small numerical differences across devices are possible.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
python -u -m experiments.v3_prepare
python -u -m experiments.v4_train --cache-v3-only
python -u -m experiments.v4_control
python -u -m experiments.v4_prepare
python -u -m experiments.v4_train --prepare-only
python -u -m experiments.v4_train --scope-size 5000
python -u -m experiments.v4_matched
python -u -m experiments.v4_eval --heldout
```

The two preparation flags are optional. The first builds `checkpoints/v4_v3_train.npz` and can run before v4 generation finishes. The second verifies the v4 snapshot and writes the development set without running a GPU job. The normal sweep performs both steps when necessary. The gate's vector file must preserve JSONL task order and list positives before hard negatives for each task. The trainer verifies the gate's SHA-256 digests for the JSONL and vector file, model, prefix, data type and shape.

For a partial run, use `--ratios 0 50 100 --sizes` for just those mixtures or `--ratios --sizes 2000 5000` for just two size comparisons. Each numbered sweep checkpoint has a JSON file of the same stem recording inputs and settings. Repeating a sweep skips matching completed files. A changed run is rejected unless `--force` explicitly selects replacement. Use a fresh checkpoint directory when changing the input snapshot, since evaluation discovers all matching checkpoint stems. A short `--steps` smoke run belongs in a separate directory from the 800-step comparison.

[Offline tests](../tests/test_v4_train.py) verify prefix selection, overlap exclusion, vector offsets, mismatched snapshot rejection and resume behaviour. The CPU smoke test substitutes the GPU allocation and training loop. It does not measure model accuracy.
