# Shared rule families

Use [the Instant-SVM dataset](https://huggingface.co/datasets/willalexm/instant-svm-tasks) to train on multiple decisions about the same examples. The default `combined_v3` includes both family releases. Select `gated` explicitly to reproduce the v2 training data.

[The genre expansion](genres.md) adds short forms, long passages and structured records. Both configurations use the same schema.

## Load without generating data

```python
from pathlib import Path
from datasets import load_dataset

Path("data").mkdir(exist_ok=True)
tasks = load_dataset("willalexm/instant-svm-tasks", "families_v3", split="train")
tasks.to_json("data/families_v3.jsonl", force_ascii=False)
```

For each family, the first two rules define two independent predicates. Every text occupies one cell of the two-by-two truth table. Each column below represents one rule in the JSONL.

| Text satisfies | a | b | not_a | not_b | both | either | a_only | b_only |
|---|---|---|---|---|---|---|---|---|
| Neither | 0 | 0 | 1 | 1 | 0 | 0 | 0 | 0 |
| A only | 1 | 0 | 0 | 1 | 0 | 1 | 1 | 0 |
| B only | 0 | 1 | 1 | 0 | 0 | 1 | 0 | 1 |
| Both | 1 | 1 | 0 | 0 | 1 | 1 | 0 | 0 |

For example, A might require an event to have a recurring schedule. B might require that participants can join asynchronously. A weekend workshop can satisfy either, both or neither. Each instruction names the actual predicates in natural language.

**Split by family.** The training, teacher and evaluation scripts group by `family_id` and reserve 10% of the families by default. Keep the file and seed identical across stages. A random split of individual rules leaks texts and frequently the exact reverse of the target labels. The scripts use only explicitly labelled examples for ordinary family tasks since even a completely unrelated background text can be positive for a negated rule.

```bash
python -m instant_svm.train --synthetic-jsonl data/families_v3.jsonl --no-public \
    --embed-model intfloat/e5-base-v2 --trainable-layers -1 --cone-center \
    --augmentation none --family-prob 0.25 --steps 2000 --eval-every 250 \
    --batch-size 32 --seed 42 --device cuda --run-name families_example
```

This is an example training recipe. To continue from v2, use the matching architecture, `--hidden-mult 0 --init-checkpoint checkpoints/v2.pt`, and the [checkpoint preparation instructions](calibration.md). This starts a fresh optimiser while keeping the trained weights and centering vector.

See [composition experiments](composition-pilot.md) for sampling modes, [distillation](distillation.md) for teacher supervision and [calibration](calibration.md) for changing the decision boundary independently of ranking.

## Generating another corpus

The following commands incur API charges. They use `OPENAI_API_KEY`, a single persistent ledger in `data/hf_dataset/usage.sqlite` and a cumulative spending limit in USD. Check the standard [GPT-6 Luna token prices](https://developers.openai.com/api/docs/models/gpt-6-luna) against the code before running. The ledger assumes $0.10 per million input tokens and $0.50 per million output tokens. It reserves a conservative maximum before every request. Calls with no returned usage retain that reservation and are skipped on restart. Do not remove or replace the ledger during a run.

```bash
python instant_svm/generate_families.py --count 4800 --workers 16 --budget 23
python -m instant_svm.audit_families --workers 16 --budget 23
python -m instant_svm.audit_families --export data/families_v3.jsonl
```

The prompts cross 60 genres with 80 topic seeds. The generator supplies four descriptions of each rule and six texts per cell. The first four pilot calls preceded an instruction to avoid announcing missing information. A second GPT-6 Luna call sees shuffled examples with no original labels and flags wording changes. The exporter discards disagreements, malformed tables, families with fewer than four retained texts per cell or two descriptions per rule, duplicate canonical rules, and normalised text collisions across families or with the project evaluation sets.

The audit uses the same model in both passes. Agreement cannot rule out shared mistakes. Some domains have obvious lexical cues, and all examples are synthetic English. The examples are correlated within a family. Counts of rule–text labels should never be interpreted as counts of independent texts.

## Release audit

The [usage ledger summary](../results/families_v3.json) records 4,800 generation attempts and 4,701 review attempts. Returned token counts imply $3.62 at standard rates. Including maximum reservations for 97 calls with missing usage brings the conservative estimate to $3.80 when rounded up to cents. These are estimates rather than an invoice. The release contains 4,209 families, 33,672 rule rows, 133,646 descriptions, 98,244 distinct texts and 785,952 labels.

The [Hub revision](https://huggingface.co/datasets/willalexm/instant-svm-tasks/commit/4a0f88bf317d2bab473c6648892b6e0f6a48b871) adds one compressed Parquet file and updates the dataset card. The [packaging script](../experiments/package_families.py) builds those files locally. Each Parquet row was compared to the JSONL and all eight label sets were recomputed from the two base predicates. The published download reproduces the GPU pilot byte for byte with the selection in [the E5 report](e5-pilot.md).
