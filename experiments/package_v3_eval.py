"""Package test-only OOD tasks without altering training or earlier evaluation shards."""

import json
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path("data/hf_dataset/v3_eval")
NAMES = {
    "challenge": "ood_challenge_v3",
    "real": "ood_commons_v3",
    "informal": "ood_prompts_v3",
}
COLUMNS = ("positives", "hard_negatives", "easy_negatives")


def norm(t):
    return re.sub(r"[\W_]+", "", t.casefold())


def package(base):
    if "ood_challenge_v3" in base or base.count("default: true") != 1:
        raise ValueError("Unexpected source card")
    seen = {}
    entries = []
    for name, config in NAMES.items():
        tasks = [
            json.loads(s)
            for s in Path(f"evals/v3_{name}.jsonl").read_text().splitlines()
        ]
        assert len({t["task_id"] for t in tasks}) == len(tasks)
        for t in tasks:
            texts = [norm(x) for k in COLUMNS for x in t[k]]
            assert (
                all(texts)
                and len(texts) == len(set(texts))
                and len(t["descriptions"]) == 3
            )
            if name != "challenge":
                assert len(t["source_urls"]) == len(texts)
            for s in texts:
                assert seen.setdefault(s, name) == name
        print(config, len(tasks), sum(v == name for v in seen.values()))
        path = ROOT / config / "test-00000-of-00001.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(tasks), path, compression="zstd")
        assert pq.read_table(path).to_pylist() == tasks
        entries.append(
            f"- config_name: {config}\n  data_files:\n  - split: test\n    path: {config}/test-*.parquet\n"
        )
    for path in (
        Path("data/hf_dataset/raw_v2.parquet"),
        Path("data/hf_dataset/families_v3/train-00000-of-00001.parquet"),
        Path("data/hf_dataset/expansion/genres_v3/train-00000-of-00001.parquet"),
    ):
        for batch in pq.ParquetFile(path).iter_batches(2048, columns=list(COLUMNS[:2])):
            for r in batch.to_pylist():
                for k in COLUMNS[:2]:
                    for t in r[k]:
                        if norm(t) in seen:
                            raise ValueError(
                                f"Normalised overlap with {path} in {seen[norm(t)]}"
                            )
    license_path = ROOT / "licenses/oasst1.txt"
    license_path.parent.mkdir(exist_ok=True)
    license_path.write_bytes(Path("evals/licenses/oasst1.txt").read_bytes())
    base = base.replace("license: cc-by-4.0", "license:\n- cc-by-4.0\n- apache-2.0")
    base = base.replace(
        "- config_name: ood_eval", "".join(entries) + "- config_name: ood_eval"
    )
    intro = """## Additional out-of-distribution evaluations

These three **test-only** configurations are separate from the training files and the original 45 tasks in `ood_eval`. Each task has three instructions in `descriptions` and lists of `positives`, `hard_negatives` and `easy_negatives`. Use the first instruction for canonical scores and the others for robustness. Keep related tasks together using `family_id`. Scores on these small, curated sets have substantial uncertainty.

| Configuration | Tasks | Distinct texts | Content |
|---|---:|---:|---|
| `ood_challenge_v3` | 60 | 720 | Original synthetic examples by a Codex agent, including ambiguous words and constraints. No human adjudication. |
| `ood_commons_v3` | 80 | 400 | Parliamentary questions, eight related decisions per family. Topic and question form can offer lexical shortcuts. |
| `ood_prompts_v3` | 24 | 192 | Selected OpenAssistant user prompts, four related intents per domain. The source corpus may occur in model pretraining. |

```python
from datasets import load_dataset

tasks = load_dataset("willalexm/instant-svm-tasks", "ood_challenge_v3", split="test")
```

The last two sets use human-written passages with derived labels. The `source_urls` entries follow positives, hard negatives, then easy negatives. We checked normalised exact passage overlap against both v3 training shards and the raw v2 corpus. This does not detect all near duplicates.

**Attribution and reuse**

- Adapted from [Commons Written Questions](https://pages.mysociety.org/uk-parl-written-questions/datasets/commons_written_questions/latest) by mySociety and UK Parliament under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Contains Parliamentary information licensed under the [Open Parliament Licence v3.0](https://www.parliament.uk/site-information/copyright-parliament/open-parliament-licence/). Salutations removed, text normalised and labels derived.
- [OpenAssistant Conversations (OASST1)](https://huggingface.co/datasets/OpenAssistant/oasst1/tree/fdf72ae0827c1cda404aff25b6603abec9e3399b), OpenAssistant contributors. The `ood_prompts_v3` configuration uses the [Apache License 2.0](licenses/oasst1.txt). Root prompts selected, whitespace normalised and labels added.

"""
    base = base.replace("## Additional genres", intro + "## Additional genres")
    base = base.replace(
        "Released under **CC BY 4.0**. The text was generated",
        "The default licence is **CC BY 4.0**. The OpenAssistant configuration uses Apache 2.0 as described above. Synthetic training text was generated",
    )
    base = base.replace(
        "## Limitations", "## Limitations of the original synthetic tasks"
    )
    (ROOT / "README.md").write_text(base)


if __name__ == "__main__":
    package(Path("data/hf_dataset/expansion/README.md").read_text())
