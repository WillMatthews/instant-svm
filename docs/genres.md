# Training across more text genres

The [Instant-SVM dataset](https://huggingface.co/datasets/willalexm/instant-svm-tasks) now has a separate `genres_v3` configuration. It uses the same columns and eight-rule truth table as [the first family release](families.md). The earlier datasets and model weights are unchanged.

## Coverage

| Measure | Original families | Genre expansion | Combined |
|---|---:|---:|---:|
| Genre labels | 60 | 260 | 320 |
| Families | 4,209 | 6,247 | 10,456 |
| Rules | 33,672 | 49,976 | 83,648 |
| Distinct texts | 98,244 | 143,014 | 241,258 |
| Rule–text labels | 785,952 | 1,144,112 | 1,930,064 |
| Multiline texts | 0 | 21,368 | 21,368 |
| Fewer than 10 words | 2,028 | 20,374 | 22,402 |
| More than 30 words | 3 | 27,336 | 27,339 |

The [published expansion](https://huggingface.co/datasets/willalexm/instant-svm-tasks/commit/4dee61ab725d65f765101b1b2b17f1ea27fd5eca) contains 12 to 44 families per new genre. Lengths use whitespace-separated words. The median increased from 14 words in the original release to 21 in the expansion.

The [release statistics](../results/genres_v3.json) include counts by genre, filtering outcomes and API usage. Returned token counts imply $9.39 in generation and review charges. Including full reservations for 264 attempts without usage reports brings the budget estimate to $9.9981 of $10. Actual charges for those attempts are unknown.

## Load the combined default

```python
from pathlib import Path
from datasets import load_dataset

repo = "willalexm/instant-svm-tasks"
combined = load_dataset(repo, split="train")  # combined_v3
Path("data").mkdir(exist_ok=True)
combined.to_json("data/families_combined.jsonl", force_ascii=False)
```

Use `domain` to select a genre. Use `family_id` to split the data. All eight rows in a family classify the same texts. The field `topic` records a writing cue and can differ from the literal subject of an individual example.

To test performance on unfamiliar genres, reserve entire domains before training. For example, to test transfer to captions, exclude the following domains from the training file. The training script can still split the remaining families for checkpoint selection.

```python
captions = {"short video captions", "photojournalism captions", "figure captions",
            "documentary subtitles", "fashion lookbook captions", "meme captions"}
train = combined.filter(lambda x: x not in captions, input_columns="domain")
test = combined.filter(lambda x: x in captions, input_columns="domain")
train.to_json("data/without_captions.jsonl", force_ascii=False)
test.to_json("data/captions.jsonl", force_ascii=False)
```

This tests transfer between synthetic genres. A real deployment still needs an independent evaluation sample from the target population.

## How diversity was introduced

- **Writing situations.** The [schedule](../instant_svm/genres.py) shuffles 200 genres in complete rounds so that high-volume categories cannot dominate early batches. Within each genre, every round uses a different writing cue. Examples include a deadline, a misunderstanding, a milestone or a change of plans.
- **Length and form.** A second schedule covers 40 short forms and 20 paragraph forms. The first emphasises fragments, symbols, abbreviations and informal spelling. The second puts relevant clues at different positions among incidental details. Additional structured batches target CSV, JSON and YAML.
- **Decision rules.** Each prompt samples two of 27 possible distinctions, including intent, chronology, evidence, corrections, uncertainty and constraints. The generator can adapt them to the genre. The two predicates imply six more tasks through negation, conjunction, inclusive disjunction and directed exclusion.
- **Language.** Prompts request English, sometimes with regional spelling and vocabulary. Regional cues are optional and not reliable labels. These are synthetic texts and the genre categories can overlap.

## Review and filtering

GPT-6 Luna wrote each batch. GPT-5.4 mini reviewed the first 100 scheduled batches. Some reviews confused text numbers with description indices. Subsequent calls used GPT-5.6 Luna and more explicit indexing instructions. The reviewer saw shuffled texts without their proposed labels and checked both predicates, genre fit and instruction equivalence. The models can share biases and disagree on ambiguous examples.

The [packaging checks](../experiments/package_genres.py) discard mismatches, flagged instructions, malformed reviews, conflicting wordings and families that lack sufficient examples after filtering. For each surviving family, at least four texts support each combination of truth values and at least two descriptions remain per rule. JSON objects and YAML mappings must parse. CSV examples require a header and a row with matching widths. These checks establish structure only.

We compare case-folded alphanumeric strings against the new batch, prior family release, raw v2 corpus and the project evaluation texts. Exact duplicates after this normalisation cause a family to be dropped. This does not catch all paraphrases or repeated styles. Validation also rebuilds all eight label sets and checks the Parquet round trip against the JSONL.

## Reproduction

Downloading is sufficient for training. Regeneration uses the paid OpenAI API and produces different texts. The three schedules share `data/hf_dataset/expansion/usage.sqlite`, separate from the first release. Each reservation uses the maximum output length and a conservative input estimate. Missing usage remains reserved. Do not remove the ledger between runs. Confirm standard prices against the [generator](https://developers.openai.com/api/docs/models/gpt-6-luna), [pilot reviewer](https://developers.openai.com/api/docs/models/gpt-5.4-mini) and [main reviewer](https://developers.openai.com/api/docs/models/gpt-5.6-luna) before generating again.

```bash
python -m instant_svm.expand_genres --structured --budget 10
python -m instant_svm.expand_genres --supplement --count 1920 --budget 10
python -m instant_svm.expand_genres --budget 10
```

The original schedules ran concurrently. Running the smaller schedules first ensures they still get coverage if the budget runs out. The [release statistics](../results/genres_v3.json) include per-genre family counts, lengths, exclusions and usage by model.
To repeat the release checks locally, place the prior files alongside the new responses and run the packager. This step makes no paid calls and does not publish files.

```bash
python - <<'PY'
from pathlib import Path
from huggingface_hub import hf_hub_download

out = Path("data/hf_dataset")
for name, dest in [
    ("README.md", "README.md"),
    ("raw/train-00000-of-00001.parquet", "raw_v2.parquet"),
    ("families_v3/train-00000-of-00001.parquet", "families_v3/train-00000-of-00001.parquet"),
]:
    local = hf_hub_download("willalexm/instant-svm-tasks", name, repo_type="dataset",
                            revision="4a0f88bf317d2bab473c6648892b6e0f6a48b871")
    (out / dest).parent.mkdir(exist_ok=True, parents=True)
    (out / dest).write_bytes(Path(local).read_bytes())
PY
python -m experiments.package_genres
```

The local outputs are `data/genres_v3.jsonl`, the Parquet shard and updated dataset card under `data/hf_dataset/expansion`, and `results/genres_v3.json`.
