# Evaluating on parliamentary questions and informal requests

These two English evaluation sets reuse public, human-authored texts. The binary rules, descriptions and labels were constructed for this project with AI assistance. Neither corpus supplies those labels directly. Both sets are reserved for evaluation.

| File | Families | Rules | Unique texts | Rule–text decisions | Positive share |
|---|---:|---:|---:|---:|---:|
| [Commons](../evals/v3_real.jsonl) | 10 | 80 | 400 | 3,200 | 25%, 50% or 75% |
| [Informal](../evals/v3_informal.jsonl) | 6 | 24 | 192 | 768 | 25% |

Each line contains three descriptions of a binary task. The first is canonical. All tasks in one family operate on exactly the same texts. Preserve these groups when splitting or estimating uncertainty. An OOD score here measures transfer to a new source with a particular mixture of topics and positives. It does not establish performance across all real-world text.

## Parliamentary questions

The [builder](../experiments/v3_real.py) uses the first part of the parliamentary subject heading to contrast two related topics. It identifies the main intent from the opening of the question. For instance, the transport family crosses rail versus road with requests for figures versus policy action. Each of the four combinations contributes ten distinct questions. The eight detectors cover the two target predicates, their complements, AND, inclusive OR and both directional exclusions.

The source contains questions tabled through 11 December 2026. Selection stops at 30 June 2026. We remove the formal address to the minister, decode HTML entities, normalise whitespace and capitalise the initial letter. We exclude some mixed or context-dependent questions, order candidates by a hash of their URLs and reject near duplicates with word-set Jaccard similarity above 0.7. The exclusions include a small list of question numbers identified during review. The set contains question text only, without the answers or member records.

The labels are proxies. A question may depend on a department name removed from the opening, or its heading may be more informative than the text. Predictable opening phrases make intent easier to recover than in spontaneous conversation. The logical operators are shared with synthetic training, so this evaluates transfer of known rules to a different text source.

**Attribution.** Adapted from [Commons Written Questions, version 0.1.0](https://pages.mysociety.org/uk-parl-written-questions/datasets/commons_written_questions/latest) by mySociety and UK Parliament, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Contains Parliamentary information licensed under the [Open Parliament Licence v3.0](https://www.parliament.uk/site-information/copyright-parliament/open-parliament-licence/). Each example retains its original Parliament URL. No official endorsement is implied.

## Informal user requests

The [builder](../experiments/v3_informal.py) uses a fixed selection of English opening prompts from [OpenAssistant Conversations](https://arxiv.org/abs/2304.07327). We selected prompts marked as reviewed, non-deleted and non-synthetic. The six domains are creative writing, computing, food, science, media and games. Each contains four groups of eight examples, with each group serving once as the positive class. One contrast separates requests to produce a complete story from requests for help planning one.

Source membership was curated by inspecting candidate prompts without model scores. The mapping from original row numbers to categories is explicit in the builder. This is a small, deliberately selected sample of volunteer requests. Ambiguous prompts and topical shortcuts are possible. There was no independent human label adjudication. No user IDs, conversation replies or profile records are included.

**Attribution.** Adapted from [OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1/tree/fdf72ae0827c1cda404aff25b6603abec9e3399b) by OpenAssistant contributors under the [Apache License 2.0](../evals/licenses/oasst1.txt). The source calls this its training shard. We use only the selected prompts for evaluation. Whitespace was normalised and labels and descriptions were added. Retain the included licence when redistributing this subset.

## Reading and rebuilding the data

In each row, concatenate `positives`, `hard_negatives` and `easy_negatives` in that order to align with `source_urls` and, where present, `source_message_ids`. OASST1 viewer links refer to row numbers in the train split. Use the stable message IDs and pinned revision to resolve changes to the viewer.

All negatives come from the same family. The half with greatest maximum lexical overlap with a positive are marked hard. Overlap is Jaccard similarity of unique lowercase ASCII letter sequences at least four characters long. This is a reproducible difficulty heuristic. No student or teacher scores entered the selection. Report full-task metrics alongside any hard-negative breakdown.

After case folding and removing non-alphanumeric characters we found no exact matches between the two sets, or against the local v3 family and genre training files, challenge set or held-out phrasing texts. This check cannot detect semantic overlap or establish what the underlying pretrained encoders saw.

Run from the repository root with the project dependencies available.

```bash
mkdir -p .cache_multitask
curl -fL https://pages.mysociety.org/uk-parl-written-questions/data/commons_written_questions/latest/written_questions.parquet \
    -o .cache_multitask/commons.parquet
curl -fL https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/fdf72ae0827c1cda404aff25b6603abec9e3399b/data/train-00000-of-00001-b42a775f407cee45.parquet \
    -o .cache_multitask/oasst.parquet
python -m experiments.v3_real --output /tmp/commons.jsonl
python -m experiments.v3_informal --output /tmp/informal.jsonl
cmp /tmp/commons.jsonl evals/v3_real.jsonl
cmp /tmp/informal.jsonl evals/v3_informal.jsonl
```

The Commons download is a rolling release. The archived evaluation JSONL is authoritative if the source changes. The original Parquet SHA-256 hashes are `8e3442ea5be53cd2705926f903dcc6cc7178c95bb399c012dd3b088807d6dbba` for Commons and `bbfadf5ed1278ba2208c837fdcad865adf65f5df55d80abadab2745db13fcb5e` for OASST1.
