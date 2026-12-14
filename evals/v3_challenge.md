# V3 challenge

[Download the test rows](v3_challenge.jsonl) · [Read the source blocks](../experiments/v3_challenge.py) · [Inspect validation checks](../tests/test_v3_challenge.py)

This challenge asks whether a classifier compiled from a short description can distinguish 60 pairs of closely related meanings or outcomes. It contains **720 distinct English texts and 180 descriptions**. Each of the six domains has ten tasks.

| Domain | Example distinction |
|---|---|
| `word_senses` | A preliminary manuscript versus a draught of air or a sports draft |
| `speech_acts` | Offering someone a ride versus asking for a ride |
| `scope_and_evidence` | Experiencing rain versus inferring it from a wet road |
| `logical_composition` | An order for tea or coffee versus an order for both |
| `time_and_quantity` | A price strictly below £10 versus exactly £10 |
| `genre_and_format` | A release note removing a feature versus warning that it may be removed |

## Format and use

There is one JSON object per line. Each task has its own `family_id`, a mnemonic `task_id` and a `domain`. The three entries of `descriptions` are the canonical instruction, a question and a short search phrase, in that order. Use each prompt separately on the same twelve texts.

- `positives` contains six matches.
- `hard_negatives` contains four near misses. They include wrong senses, missing requirements and boundary cases.
- `easy_negatives` contains two clear nonmatches. They can be topically unrelated or clearly outside the requested class.

The only split is **test**. Keep all prompts and texts out of training, calibration, threshold fitting and checkpoint selection. Assess each rule with only the information supplied in the text. A possibility of meeting a requirement is insufficient when the instruction demands that it actually happened.

Compute AUC, F1 at the model's fixed threshold and rejection rate on hard negatives per task. Average over tasks with equal weights. Report canonical and rephrased performance separately. All three phrasings share texts and labels. For paired uncertainty estimates, resample whole tasks with all their phrasings together. With just twelve examples per task, an isolated movement of one hard negative changes that task's hard-negative accuracy by 25 percentage points.

## Provenance and limitations

A Codex agent composed the examples, instructions and labels directly for this benchmark. The dialogues, records and bibliographic snippets are original illustrative material. The script renders fixed text blocks without making model calls. No human annotation, independent label adjudication or empirical difficulty filtering was performed. The challenge was constructed separately from the training-data generator using known weaknesses as design targets. It measures behaviour on deliberately constructed contrasts. It cannot estimate deployment prevalence or performance on naturally sampled traffic.

The renderer checks counts, distinct task identifiers and uniqueness across all texts and prompts after Unicode case folding and removal of non-alphanumeric characters. No exact matches under this normalisation were found against OOD-5, OOD-40, the 200 held-out phrasing tasks, the two local training pilots, or the 33,672 family and 49,976 genre training rows checked at release. Similar concepts and paraphrases can still occur in both training and test data. The checks do not establish semantic independence or rule out overlap with other corpora.

## Verification

From the repository root, run the first two commands without downloading training data. The third command checks the local training files when present.

```bash
python experiments/v3_challenge.py --check
python -m pytest -q tests/test_v3_challenge.py
python experiments/v3_challenge.py --check --against data/families_pilot.jsonl data/e5_pilot.jsonl data/families_v3.jsonl data/genres_v3.jsonl
```

The SHA-256 digest of the UTF-8 JSONL is `5963fd29ec602ae91860b107be21df77822b7ee154088b17170f1737c7814efb`. Running the renderer without `--check` rewrites that file from its source blocks.
