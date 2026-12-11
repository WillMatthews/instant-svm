"""Replace templated task descriptions with varied phrasings.

For each task, keeps descriptions[0] (the canonical "Detect when ..." form, used for validation)
and replaces the rest with N rewrites in styles sampled from STYLES, conditioned on a few of the
task's own positives and hard negatives so that exclusion / pos-neg specs name real near-misses.

    uv run python -u -m instant_svm.augment_descriptions \
        --input data/synthetic_gated_v2.jsonl --output data/synthetic_gated_v2_desc.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from instant_svm.data_gen import USAGE, chat_json

STYLES = {
    "label": "a bare category label of 1-4 words, as on a dashboard or inbox folder",
    "tag": "a tag/slug such as '#refund-request' or 'billing/dispute'",
    "terse_lower": "a terse all-lowercase fragment typed quickly, may use '/' or abbreviations",
    "typo": "a casual instruction with one or two realistic typos",
    "colleague": "a conversational request to a colleague to find or flag these messages",
    "verb_varied": "an imperative starting with a verb other than detect/check/identify (flag, catch, find, spot, surface, route, filter, pull, mark...)",
    "question": "a yes/no question about one message, NOT starting with 'Is this' or 'Does this'",
    "persona": "a sentence giving the speaker's role or product context, then what they want caught",
    "spec_long": "a precise 2-3 sentence spec stating what counts and what explicitly does not",
    "pos_neg": "an explicit 'positive: ... / negative: ...' spec where the negative side names the near-misses",
    "exclusion": "a short rule 'X, but not Y' or 'X except Y', where Y is a realistic near-miss",
    "noun_phrase": "a noun phrase naming the class of texts (e.g. 'Complaints about late deliveries')",
    "messages_where": "a phrase starting 'messages where' / 'posts in which' / 'emails that'",
    "anything_about": "a loose phrase like 'anything about ...' or 'stuff related to ...'",
    "example_driven": "a description that includes one short quoted example of a match",
    "conditional": "an 'If a message ..., mark it' or 'Whenever someone ..., flag it' rule",
    "true_false": "a programmer-style spec: 'returns true if ...; false if ...'",
    "second_person": "a sentence addressed to the classifier: 'You're looking for ...'",
    "only_if": "a strict rule using 'only' (e.g. 'Only messages that ...'), stating the key condition",
    "formal": "a formal, policy-document style definition",
}

BANNED = re.compile(r"^\s*(detect|check|identify|text that|is this|is the text)\b", re.I)

PROMPT = """A binary text classifier is defined by:
Task: "{idea}"
Canonical description: "{desc}"
Examples that MATCH: {pos}
Near-misses that do NOT match: {neg}

Write one new description of this SAME classifier in each style below, as real users would type them.
Every rewrite must keep the same meaning: anything that matches the task matches it, and the near-misses still don't.
Do not copy the examples verbatim except in 'example_driven'. Vary vocabulary across rewrites.
Never begin with "Detect", "Check", "Identify", "Text that", "Is this" or "Is the text".

Styles:
{styles}

Return STRICT JSON mapping each style key to one string: {{{keys}}}
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--n-styles", type=int, default=14)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--llm-model", default="gpt-6-luna")
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise SystemExit("Set OPENAI_API_KEY.")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")

    rows = [json.loads(l) for l in args.input.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    done: set[str] = set()
    if args.output.exists():
        done = {json.loads(l)["idea"] for l in args.output.read_text(encoding="utf-8").splitlines() if l.strip()}
        print(f"Resuming: {len(done)} tasks already augmented")
    todo = [r for r in rows if r["idea"] not in done]

    def one(i: int, rec: dict) -> dict:
        rng = random.Random(f"{args.seed}:{rec['idea']}")
        keys = rng.sample(list(STYLES), args.n_styles)
        pos = json.dumps(rng.sample(rec["positives"], min(3, len(rec["positives"]))))
        neg = json.dumps(rng.sample(rec["hard_negatives"], min(3, len(rec["hard_negatives"]))))
        resp = chat_json(
            PROMPT.format(
                idea=rec["idea"], desc=rec["descriptions"][0], pos=pos, neg=neg,
                styles="\n".join(f"- {k}: {STYLES[k]}" for k in keys),
                keys=", ".join(f'"{k}": "..."' for k in keys),
            ),
            model=args.llm_model, api_key=api_key, base_url=base_url,
            reasoning_effort=args.reasoning_effort or None,
        )
        canonical = rec["descriptions"][0]
        new, styles, seen = [canonical], ["canonical"], {canonical.lower()}
        for k in keys:
            s = resp.get(k)
            if not isinstance(s, str) or len(s.strip()) < 2:
                continue
            s = s.strip()
            if BANNED.match(s) or s.lower() in seen:
                continue
            seen.add(s.lower())
            new.append(s)
            styles.append(k)
        out = dict(rec)
        out["descriptions"] = new
        out["description_styles"] = styles
        return out

    t0 = time.perf_counter()
    lock = threading.Lock()
    n_ok = n_fail = 0
    with args.output.open("a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(one, i, r) for i, r in enumerate(todo)]
        for k, fut in enumerate(as_completed(futs), 1):
            try:
                rec = fut.result()
            except Exception as exc:  # noqa: BLE001
                n_fail += 1
                if n_fail <= 5:
                    print(f"[warn] {exc}")
                continue
            with lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                n_ok += 1
            if k % 250 == 0 or k == len(todo):
                print(f"[{k}/{len(todo)}] ok={n_ok} fail={n_fail} {time.perf_counter() - t0:.0f}s usage={USAGE}", flush=True)
    print(f"Done: {n_ok} augmented, {n_fail} failed | usage={USAGE}")


if __name__ == "__main__":
    main()
