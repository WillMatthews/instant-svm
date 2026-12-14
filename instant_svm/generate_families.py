"""Generate synthetic truth tables and independently re-label shuffled examples.

Run as a script. Each call reserves its maximum cost on disk before sending.
The ledger also counts timeouts and interrupted calls at their maximum.
"""

import argparse
import concurrent.futures
import json
import os
import random
import sqlite3
import threading
import urllib.error
import urllib.request
from contextlib import closing
from pathlib import Path

# Serialize short ledger writes within each process. Independent workers also
# acquire SQLite's write lock. Network calls stay outside both locks.
_LEDGER_LOCK = threading.Lock()
MODEL = "gpt-6-luna"
ROOT = Path("data/hf_dataset")
GENRES = [
    "incident logs",
    "code review comments",
    "commit summaries",
    "API documentation",
    "technical release notes",
    "inline code comments",
    "bug tracker tickets",
    "helpdesk transcripts",
    "status page updates",
    "engineering design notes",
    "research abstracts",
    "peer review reports",
    "grant summaries",
    "library catalog entries",
    "newspaper headlines",
    "short news briefs",
    "job listings",
    "property listings",
    "product descriptions",
    "auction listings",
    "recipes",
    "menu entries",
    "restaurant reviews",
    "consumer reviews",
    "forum replies",
    "travel guides",
    "transit alerts",
    "hotel descriptions",
    "itinerary notes",
    "museum labels",
    "event announcements",
    "class schedules",
    "lecture notes",
    "assignment instructions",
    "school newsletters",
    "community bulletin posts",
    "customer email",
    "meeting minutes",
    "chat snippets",
    "personal diary entries",
    "social media posts",
    "workplace reminders",
    "policy excerpts",
    "contract clauses",
    "public notices",
    "FAQ answers",
    "survey responses",
    "business reports",
    "shipment updates",
    "maintenance records",
    "inspection checklists",
    "volunteer adverts",
    "radio transcripts",
    "sports commentary",
    "film reviews",
    "book blurbs",
    "podcast descriptions",
    "exhibition reviews",
    "shopping lists",
    "catalog descriptions",
]
TOPICS = [
    "urban gardening",
    "ceramics",
    "neighbourhood libraries",
    "local cycling",
    "public transport",
    "university admissions",
    "climate adaptation",
    "small business payroll",
    "international shipping",
    "baking",
    "energy efficiency",
    "wildlife conservation",
    "interior design",
    "cultural festivals",
    "music production",
    "food allergies",
    "bilingual education",
    "data visualisation",
    "architecture",
    "hiking",
    "home renovation",
    "furniture restoration",
    "winter sports",
    "public parks",
    "solar panels",
    "clothing alterations",
    "mobile photography",
    "film festivals",
    "collectible toys",
    "online education",
    "art conservation",
    "theatre productions",
    "coffee shops",
    "recycling",
    "vintage cars",
    "independent publishing",
    "marine research",
    "public broadcasting",
    "gym memberships",
    "landscaping",
    "local elections",
    "air travel",
    "fruit orchards",
    "freight rail",
    "pet adoption",
    "cloud storage",
    "aquariums",
    "urban planning",
    "printing",
    "industrial design",
    "dairy alternatives",
    "charity fundraising",
    "online retail",
    "language translation",
    "project management",
    "subscription billing",
    "conferences",
    "water conservation",
    "electric vehicles",
    "digital accessibility",
    "warehouse inventory",
    "package tracking",
    "audio equipment",
    "international travel",
    "board games",
    "rental housing",
    "childcare scheduling",
    "textile manufacturing",
    "camping equipment",
    "remote work",
    "family reunions",
    "secondhand markets",
    "plant care",
    "community sports",
    "customer loyalty",
    "science museums",
    "air quality",
    "search software",
    "food delivery",
    "team scheduling",
]
AXES = [
    "intent",
    "specific concrete details",
    "timing or frequency",
    "constraints",
    "stance",
    "action or outcome",
    "certainty",
    "availability",
    "changes",
    "cost or quantity",
]
RULES = {
    "a": {1, 3},
    "b": {2, 3},
    "not_a": {0, 2},
    "not_b": {0, 1},
    "both": {3},
    "either": {1, 2, 3},
    "a_only": {1},
    "b_only": {2},
}


def prompt(genre, topic, seed):
    x, y = random.Random(seed).sample(AXES, 2)
    return f"""Build a realistic synthetic classification benchmark in English. Genre: {genre}. Setting: {topic}.
Within that genre pick two useful, independent, observable binary properties A and B. Draw inspiration from {x} and {y}. If setting is awkward use it loosely. Do NOT make either property mere membership in the setting or genre. Avoid vague or ambiguous rules. No real personal information. Use fictional details.
Return one JSON object. Field "rules" maps each key below to exactly 4 short standalone equivalent instructions (plain precise detector, terse search phrase, casual question, conversational request). Fully spell out each property each time; never refer to A, B, other instructions or the dataset. State general predicates on text; do not require membership in the genre. Negation means absence of the entire predicate including unrelated cases.
a: A regardless of B
b: B regardless of A
not_a: logical complement of a
not_b: logical complement of b
both: both properties required
either: at least one (including both)
a_only: A but excluding B
b_only: B but excluding A
Also return four fields "neither","a_only","b_only","both" each an array of exactly 6 DIFFERENT authentic short texts (6-30 words) meeting precisely that truth assignment. Match genre across cells, mix lengths and styles within each. Use indirect expressions, misleading near misses, varied vocabulary. Missing information must simply be absent. Never announce absence (avoid "no mention", "unspecified", "not stated", "without saying", etc.). In each cell vary the subject and structure; never pair by rewriting one template. Most examples should be concise and natural. Do not obsess over exact dates or numbers. No labels/prefixes or repeated templates. Ensure every example unambiguously matches the rules. Output JSON only."""


def request(key, message, limit, budget, *, root=None, model=MODEL, transport=None, schema=None):
    # Prices in tenths of a microdollar per token. UTF-8 byte count upper bounds
    # text tokens, with slack for chat framing. No automatic paid retries.
    root = root or ROOT
    # Store whole tenths of a microdollar, rounding up fractional charges.
    input_rate, output_rate = {MODEL: (10, 50), "gpt-5.4-mini": (75, 450), "gpt-5.6-luna": (20, 120)}[model]

    def cost(p, c):
        return (p * input_rate + c * output_rate + 9) // 10

    reserve = cost(len(message.encode()) + 512 + (len(json.dumps(schema)) if schema else 0), limit)
    with _LEDGER_LOCK, closing(sqlite3.connect(root / "usage.sqlite", timeout=60)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM calls WHERE id=?", (key,)).fetchone():
            return
        total = db.execute("SELECT COALESCE(SUM(cost),0) FROM calls").fetchone()[0]
        if total + reserve > int(budget * 10_000_000):
            raise RuntimeError("Generation budget reached")
        db.execute("INSERT INTO calls VALUES(?,?,0,0)", (key, reserve))
    body = {
        "model": model,
        "messages": [{"role": "user", "content": message}],
        "response_format": {"type": "json_schema", "json_schema": schema} if schema else {"type": "json_object"},
        "max_completion_tokens": limit,
        "reasoning_effort": "none",
        "service_tier": "default",
    }
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
        },
    )
    try:
        if transport is not None:
            response = transport(req)
        else:
            with urllib.request.urlopen(req, timeout=150) as r:
                response = json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"API HTTP {e.code}: {json.load(e)['error'].get('param')}") from None
    u = response["usage"]
    p, c = u["prompt_tokens"], u["completion_tokens"]
    with _LEDGER_LOCK, closing(sqlite3.connect(root / "usage.sqlite", timeout=60)) as db, db:
        db.execute("UPDATE calls SET cost=?,p=?,c=? WHERE id=?", (cost(p, c), p, c, key))
    (root / (key + ".json")).write_text(response["choices"][0]["message"]["content"] or "")


def unpack(obj):
    rules = obj["rules"]
    cells = [obj[k] for k in ("neither", "a_only", "b_only", "both")]
    if not all(isinstance(c, list) and len(c) == 6 for c in cells):
        raise ValueError("cell size")
    texts = [t for cell in cells for t in cell]
    if not all(isinstance(t, str) and 5 <= len(t.strip()) <= 600 for t in texts):
        raise ValueError("text length")
    if len({normalize(t) for t in texts}) != 24:
        raise ValueError("duplicate")
    for k in RULES:
        if (
            not isinstance(rules[k], list)
            or len(rules[k]) != 4
            or not all(isinstance(d, str) and 3 <= len(d.strip()) <= 350 for d in rules[k])
        ):
            raise ValueError("descriptions")
    return rules, texts


def normalize(t):
    return "".join(c for c in t.casefold() if c.isalnum())


def jobs():
    pairs = [(g, t) for g in GENRES for t in TOPICS]
    random.Random(42).shuffle(pairs)
    return pairs


def generate(i):
    g, t = PAIRS[i]
    try:
        request(f"gen{i}", prompt(g, t, i), 3400, ARGS.budget)
    except (OSError, RuntimeError) as exc:
        print(i, str(exc)[:90], flush=True)
        if "HTTP 4" in str(exc) or "budget" in str(exc):
            raise


def setup(root=None):
    root = root or ROOT
    root.mkdir(exist_ok=True, parents=True)
    with closing(sqlite3.connect(root / "usage.sqlite")) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS calls(id TEXT PRIMARY KEY,cost INTEGER,p INTEGER,c INTEGER)")


def rows(i, genre, topic, rules, cells):
    for rule, positive in RULES.items():
        yield {
            "family_id": f"v3-{i:04}",
            "domain": genre,
            "topic": topic,
            "rule": rule,
            "idea": rules[rule][0],
            "descriptions": rules[rule],
            "positives": [t for j, c in enumerate(cells) if j in positive for t in c],
            "hard_negatives": [t for j, c in enumerate(cells) if j not in positive for t in c],
            "llm_model": MODEL,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=float, required=True)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    ARGS = parser.parse_args()
    if not 0 < ARGS.budget <= 25:
        parser.error("Budget must be within (0,25]")
    PAIRS = jobs()
    setup()
    with concurrent.futures.ThreadPoolExecutor(ARGS.workers) as pool:
        for _ in pool.map(generate, range(min(len(PAIRS), ARGS.count))):
            pass
