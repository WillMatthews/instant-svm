"""Build a compositional evaluation from human-authored UK Commons questions.

Run from the repo root with the source Parquet file in .cache_multitask.
See docs/v3-real.md for attribution, licensing, provenance and limitations.
"""

import argparse
import hashlib
import html
import json
import re
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

SOURCE = "https://pages.mysociety.org/uk-parl-written-questions/datasets/commons_written_questions/latest"
LICENSE = "https://creativecommons.org/licenses/by/4.0/"
OPL = "https://www.parliament.uk/site-information/copyright-parliament/open-parliament-licence/"
CREDIT = (
    f"Adapted from Commons Written Questions (mySociety and UK Parliament), {SOURCE}, CC BY 4.0, {LICENSE}. "
    f"Contains Parliamentary information licensed under the Open Parliament Licence v3.0. {OPL} "
    "Salutations removed, text normalised and labels derived."
)
# Domain, two parliamentary headings, topic phrases for the first heading,
# and two contrasting intents. No keywords from the target model are used.
FAMILIES = [
    (
        "transport",
        "Railways",
        "Roads",
        "rail transport",
        "the railway system",
        "figures",
        "action",
    ),
    (
        "healthcare",
        "Dental Services",
        "General Practitioners",
        "dental care",
        "dentistry",
        "action",
        "assessment",
    ),
    (
        "education",
        "Teachers",
        "Pupils",
        "school teachers",
        "teaching staff",
        "figures",
        "action",
    ),
    (
        "benefits",
        "Universal Credit",
        "Pension Credit",
        "Universal Credit",
        "the Universal Credit benefit",
        "action",
        "figures",
    ),
    (
        "driver licensing",
        "Driving Tests",
        "Driving Licences",
        "driving tests",
        "driver examinations",
        "assessment",
        "figures",
    ),
    (
        "post-school education",
        "Apprentices",
        "Students",
        "apprenticeships",
        "apprentices",
        "figures",
        "assessment",
    ),
    (
        "shipping and aviation",
        "Shipping",
        "Aviation",
        "shipping",
        "maritime transport",
        "action",
        "assessment",
    ),
    (
        "childcare and school meals",
        "Free School Meals",
        "Childcare",
        "free school meals",
        "free meals for pupils",
        "assessment",
        "action",
    ),
    (
        "energy",
        "Solar Power",
        "Wind Power",
        "solar energy",
        "solar power",
        "assessment",
        "action",
    ),
    (
        "food and farming",
        "Agriculture",
        "Food",
        "farming",
        "agriculture",
        "action",
        "assessment",
    ),
]
INTENTS = {
    "figures": (
        r"how many |what (?:number|proportion|percentage) ",
        "asks for a count or proportion",
        "requests numerical figures",
    ),
    "action": (
        (
            r"what (?:steps|actions?|measures) |whether (?:he|she|his department|her department) "
            r"(?:plans|is taking|has plans|intends) "
        ),
        "asks about actions taken or planned",
        "seeks information on policy measures or plans",
    ),
    "assessment": (
        r"what assessment|whether .{1,40}made (?:a|an) .{0,18}assessment",
        "asks about an assessment",
        "requests information on an evaluation",
    ),
}
# The first bit denotes the target topic and the second bit denotes the target intent.
RULES = {
    "topic": {2, 3},
    "intent": {1, 3},
    "not_topic": {0, 1},
    "not_intent": {0, 2},
    "both": {3},
    "either": {1, 2, 3},
    "topic_only": {2},
    "intent_only": {1},
}
SKIP = re.compile(
    r"constituency|pursuant|reference|https?://|hon\.|\b(?:sir|mr|dr|ms|prof|mrs|constituent|member for|case|"
    r"ref|named|defence|military|armed|naval|weapon\w*|armour\w*|securit\w*|shoot\w*|attack\w*)\b|\d{6}|[<>@;]",
    re.IGNORECASE,
)
# Manual review excluded ambiguous or context-dependent examples by Commons UIN.
EXCLUDE = {
    "3784",
    "4895",
    "6805",
    "31689",
    "12624",
    "110650",
    "91256",
    "6212",
    "116106",
    "30762",
    "123282",
    "111767",
    "24993",
    "28234",
    "80749",
    "10839",
    "6878",
    "23644",
    "47153",
    "108071",
    "98047",
    "108068",
    "23645",
    "4290",
    "6002",
    "9941",
}


def descriptions(rule, context, topic, alternative, intent):
    _, kind, paraphrase = INTENTS[intent]
    negative = kind.replace("asks ", "does not ask ")
    p = f"is primarily about {topic}"
    q = f"focuses on {alternative}"
    main, variant, spec = {
        "topic": (p, q, f"The main topic is {topic}."),
        "intent": (kind, paraphrase, f"In {context}, the question {kind}."),
        "not_topic": (
            f"is not primarily about {topic}",
            f"does not focus on {alternative}",
            f"Exclude questions about {topic}.",
        ),
        "not_intent": (
            negative,
            f"is not one that {paraphrase}",
            f"In {context}, exclude any question that {kind}.",
        ),
        "both": (
            f"{p} and {kind}",
            f"{q} and {paraphrase}",
            f"Require both conditions. The question {p}. It {kind}.",
        ),
        "either": (
            f"{p} or {kind} or both",
            f"{q} or {paraphrase}",
            f"Either condition suffices. It {p}. It {kind}.",
        ),
        "topic_only": (
            f"{p} but {negative}",
            f"{q}, excluding any question that {paraphrase}",
            f"Include questions about {topic} unless the question {kind}.",
        ),
        "intent_only": (
            f"{kind} but does not concern {topic}",
            f"{paraphrase}, excluding questions about {alternative}",
            f"Require a question that {kind}. Exclude {topic}.",
        ),
    }[rule]
    if rule in {"intent", "not_intent"}:
        return [
            f"Given a question on {context}, detect whether it {main}.",
            f"Find a question on {context} that {variant}.",
            spec,
        ]
    return [
        f"Detect whether the question {main}.",
        f"Find a question that {variant}.",
        spec,
    ]


def key(s):
    return hashlib.sha256(s.encode()).hexdigest()


def words(s):
    return frozenset(re.findall(r"[a-z]{4,}", s.lower()))


def candidates(path):
    cols = ["heading", "questionText", "dateTabled", "url"]
    relevant = {h for f in FAMILIES for h in f[1:3]}
    groups = defaultdict(list)
    for batch in pq.ParquetFile(path).iter_batches(columns=cols):
        for row in batch.to_pylist():
            head = (row["heading"] or "").split(":")[0]
            if head not in relevant or row["dateTabled"][:10] > "2026-06-30":
                continue
            url = row["url"]
            if not url or url.rstrip("/").split("/")[-1] in EXCLUDE:
                continue
            text = html.unescape(row["questionText"] or "")
            text = re.sub(r"^To ask [^,]+,\s*", "", text)
            text = " ".join(text.split())
            if not 55 < len(text) < 295 or SKIP.search(text):
                continue
            for intent, (pattern, _, _) in INTENTS.items():
                if re.match(pattern, text, re.IGNORECASE):
                    groups[head, intent].append((text[0].upper() + text[1:], url))
    return groups


def select(rows, used, n):
    selected = []
    for text, url in sorted(rows, key=lambda item: key(item[1])):
        tokens = words(text)
        if any(len(tokens & prev) > 0.7 * len(tokens | prev) for prev in used):
            continue
        selected.append((text, url))
        used.append(tokens)
        if len(selected) == n:
            return selected
    raise ValueError(f"Insufficient distinct examples, found {len(selected)} of {n}")


def difficulty(example, positive_tokens):
    tokens = words(example[0])
    return max(len(tokens & p) / len(tokens | p) for p in positive_tokens)


def build(path):
    groups = candidates(path)
    used = []
    for domain, topic_head, foil_head, topic, alt, intent, foil in FAMILIES:
        family = f"commons_{domain}".replace(" ", "_").replace("-", "_")
        cells = [
            select(groups[h, k], used, 10)
            for h in (foil_head, topic_head)
            for k in (foil, intent)
        ]
        for rule, positive in RULES.items():
            pos, neg = [], []
            for i, cell in enumerate(cells):
                (pos if i in positive else neg).extend(cell)
            pos.sort(key=lambda x: key(x[0]))
            positive_tokens = [words(text) for text, _ in pos]
            neg.sort(key=lambda x: (-difficulty(x, positive_tokens), key(x[0])))
            hard, easy = neg[: len(neg) // 2], neg[len(neg) // 2 :]
            yield {
                "domain": domain,
                "family_id": family,
                "task_id": f"{family}_{rule}",
                "rule": rule,
                "descriptions": descriptions(rule, domain, topic, alt, intent),
                "positives": [x for x, _ in pos],
                "hard_negatives": [x for x, _ in hard],
                "easy_negatives": [x for x, _ in easy],
                "source_urls": [url for _, url in pos + hard + easy],
                "license": "cc-by-4.0",
                "attribution": CREDIT,
            }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--source", type=Path, default=Path(".cache_multitask/commons.parquet")
    )
    ap.add_argument("--output", type=Path, default=Path("evals/v3_real.jsonl"))
    args = ap.parse_args()
    tasks = list(build(args.source))
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in tasks)
    )
    print(len(tasks), "tasks,", len(FAMILIES), "families,", args.output)


if __name__ == "__main__":
    main()
