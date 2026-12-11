# OOD-40: hand-written out-of-distribution tasks

40 binary tasks, none used in training, in 4 groups of 10:

| File | Theme |
|---|---|
| `part_a.json` | Workplace, email, support and commerce (billing disputes, escalation, phishing, resignations, …) |
| `part_b.json` | Genres other than messages: product reviews, headlines, git commits, log lines, recipes, abstracts, social posts, job ads, property listings, code comments |
| `part_c.json` | Pragmatics, tone and stance (sarcasm, hedging, passive-aggression, apology, advice, prediction, boasting, …) |
| `part_d.json` | Compositional logic: 3 negated tasks (`NOT about sports`), 3 exclusions (`X but not Y`), 2 disjunctions, 2 broad topics |

Each task has a canonical "Detect when a piece of text …" description, 10 rephrasings in fixed styles
(the same styles as `evals/phrasings_ood.json`), about 20 positives, 15 adversarial hard negatives and 10 easy negatives.

**Provenance.** The tasks were written by Claude sub-agents, not by the `gpt-6-luna` training-data generator, so the
set is independent of the generator's style. They are LLM-written, not human-written. They have no exact or
normalised-text overlap with the v1 or v2 training data, or with `tasks_data.py`.

**Label audit.** `gpt-6-luna` (reasoning effort: medium) independently labelled all 2,600 texts against the canonical
descriptions. It disagreed on 12 (0.5%). After review, 7 of our labels were correct per each task's written spec,
and 5 genuinely ambiguous texts were removed, leaving 2,595 texts.

**Ceiling.** `oracle.json` holds a 5-fold supervised `LinearSVC` per task on `e5-base-v2` embeddings: mean AUC 0.920.
Tone tasks such as `passive_aggressive` (0.648) and `rhetorical_question` (0.668) sit near the linear limit of the
embedding space, so they're informative for architectures that aren't a single hyperplane.

Benchmark any model with `instant_svm/bench.py`. It is also published as the `ood_eval` config of
[`willalexm/instant-svm-tasks`](https://huggingface.co/datasets/willalexm/instant-svm-tasks), together with the 5 original OOD tasks.
