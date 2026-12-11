"""High-throughput synthetic task & adversarial hard-negative data engine for instant-svm.

Generates diverse binary classification tasks via any OpenAI-compatible chat API
(OpenAI, OpenRouter, Groq, local vLLM, Ollama, etc.) using concurrent workers,
and optionally quality-gates each task by fitting a 5-fold LinearSVC on frozen
text embeddings (can run inline or as a fast GPU post-pass via `--gate-input`).

Example usage:
    # 1. Fast concurrent LLM generation (skip inline CPU embedding gate)
    uv run python -m instant_svm.data_gen \
        --output data/synthetic_raw.jsonl \
        --llm-model gpt-6-luna \
        --num-tasks 1200 \
        --workers 20 \
        --skip-quality-gate

    # 2. Fast GPU quality-gating pass (embeds all tasks once on CUDA + fits 5-fold LinearSVCs)
    python3 -m instant_svm.data_gen \
        --gate-input data/synthetic_raw.jsonl \
        --output data/synthetic_gated.jsonl \
        --embed-model intfloat/e5-base-v2 \
        --device cuda
"""

from __future__ import annotations

import os
import sys

# Keep CPU-only by default unless user explicitly passes --device cuda
if "--device" not in sys.argv or (
    "--device" in sys.argv and sys.argv[sys.argv.index("--device") + 1] == "cpu"
):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import random
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

from benchmark_separability import get_prefixes

SEED_DOMAINS = [
    # Emotions, tone & interpersonal affect
    "positive emotions: happiness, joy, relief, pride, gratitude, awe, nostalgia",
    "negative emotions: anger, sadness, grief, anxiety, embarrassment, disgust, envy",
    "subtle tone: sarcasm, irony, passive-aggressiveness, enthusiasm, skepticism, condescension",
    "interpersonal warmth: empathy, encouragement, apology, forgiveness, appreciation",
    # Pragmatics & speech acts (critical for general-purpose detectors!)
    "directives and requests: asking someone to perform a task, delegating, polite favors, reminders",
    "questions vs statements: factual questions, rhetorical questions, clarification requests, advice seeking",
    "commitments and refusals: making a promise, declining politely, hedging, expressing uncertainty, agreeing",
    "warnings, alerts, and urgency: immediate deadlines, time pressure, emergencies, safety hazards, low-priority notes",
    "complaints, criticism, and praise: constructive feedback, harsh criticism, compliments, rants",
    # Workplace, calendar & operations
    "calendar and meeting coordination: arranging, rescheduling, shortening, or cancelling calls and meetings",
    "project management: blockers, status updates, milestones, scope creep, handoffs, postmortems",
    "hiring, HR, and workplace policy: interviews, PTO, onboarding, performance reviews, resignations",
    "sales and B2B negotiation: pricing objections, buying intent, churn risk, contract renewals, demos",
    # Engineering, IT & technical support
    "software bugs and incidents: crashes, regressions, latency spikes, outages, error logs, broken UI",
    "software engineering workflow: feature requests, PR reviews, refactoring, deployments, documentation",
    "cybersecurity and privacy: phishing, credential leaks, unauthorized access, vulnerability disclosures",
    "hardware and IT helpdesk: broken devices, wifi outages, access permissions, printer/equipment issues",
    # Consumer, finance & commerce
    "customer support: refunds, returns, order cancellations, missing packages, billing disputes",
    "e-commerce product reviews: durability complaints, sizing issues, value for money, shipping speed",
    "personal finance and banking: fraud alerts, loan applications, budgeting, tax questions, transfers",
    "investing and business news: earnings beats, layoffs, mergers, fundraising, market regulation",
    # Everyday life & specialized domains
    "travel and transit: flight delays, hotel bookings, itinerary changes, customs, lost luggage",
    "health and medicine: describing symptoms, booking doctor visits, prescriptions, side effects, fitness",
    "food, cooking, and dining: dietary restrictions, restaurant reviews, recipes, food safety",
    "home maintenance and real estate: plumbing/electrical repairs, lease terms, moving, landlord disputes",
    "legal and compliance: NDAs, liability, intellectual property, consumer rights, terms of service",
    "education and academia: homework help, grading disputes, research citations, study tips",
    "content moderation and trust: spam, self-promotion, misinformation, harassment, clickbait",
    "writing style and structure: formal vs casual register, first-person stories, lists, comparisons, analogies",
    "logical and epistemic markers: cause-and-effect claims, speculation, statistical claims, contradictions",
    "news, science, and environment: climate events, space discoveries, public policy, elections",
    "entertainment, sports, and hobbies: spoilers, game recaps, book recommendations, gaming bugs",
    "compound and multi-condition rules: disjunctions (A, B, or C) and exclusions (X but not Y) in everyday messages",
    "personal relationships and social plans: inviting friends, cancelling plans, giving gifts, family news",
    "logistics, shipping, and supply chain: warehouse delays, customs holds, inventory shortages, delivery ETAs",
    "automotive and commuting: car trouble, traffic incidents, parking tickets, EV charging",
]

TASK_IDEA_PROMPT = """Generate {n} distinct, concrete binary text-detection task ideas in the area:
"{domain}"

Guidelines:
- Make each task a realistic detector someone would deploy on incoming messages, emails, posts, or documents.
- Mix single-concept detectors ("Detect when text expresses..."), specific intent detectors ("Detect when someone is asking to..."), stylistic/pragmatic detectors ("Detect when a message uses a sarcastic tone"), and compound disjunctive detectors ("Detect when text is about arranging, moving, or cancelling...").
- Keep each idea crisp (1 sentence) and unambiguous so humans would strongly agree on +1 vs -1 labels.

{avoid}Return STRICT JSON:
{{"ideas": ["clear task idea 1", ...]}}
"""

IDEA_CHUNK = 40          # max ideas requested per brainstorming call
AVOID_LIST_MAX = 80      # how many prior ideas to show the model as "do not repeat"

USAGE = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
_USAGE_LOCK = threading.Lock()


def _record_usage(usage: dict | None) -> None:
    if not usage:
        return
    with _USAGE_LOCK:
        USAGE["calls"] += 1
        USAGE["prompt_tokens"] += int(usage.get("prompt_tokens", 0))
        USAGE["completion_tokens"] += int(usage.get("completion_tokens", 0))
        USAGE["reasoning_tokens"] += int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0))


TASK_DATA_PROMPT = """You are creating high-quality binary classification training data for a text detector:
Task: "{idea}"

Produce STRICT JSON with:
1. "descriptions": 6 varied natural-language ways a user might describe this detector:
   - Imperative ("Detect when a piece of text ...")
   - Casual user prompt ("Check if this message ...")
   - Question ("Is this text ...?")
   - Concise label/rule ("Text that ...")
   - Detailed paraphrase with synonyms
   - Short 3-8 word phrase
2. "positives": {n_pos} diverse, natural texts that clearly match the task (+1).
   - Vary length (5 to 35 words), tone, register, and vocabulary.
   - CRITICAL: Do NOT repeat the same trigger keyword in every example; include implicit and paraphrased ways people express this in real life!
3. "hard_negatives": {n_hneg} adversarial near-miss texts that do NOT match the task (-1), specifically crafted to defeat naive keyword/topic similarity:
   - Same topic/keywords but opposite sentiment, intent, or outcome
   - Explicit negations ("not ...", "no need to ...", "isn't ...")
   - Talking ABOUT the concept in the abstract, past tense, or third person instead of exhibiting it
   - Adjacent / closely related intents that fall outside the rule
   - Sarcasm where relevant

Return ONLY valid JSON:
{{
  "descriptions": [...],
  "positives": [...],
  "hard_negatives": [...]
}}
"""


def chat_json(
    prompt: str,
    model: str,
    api_key: str,
    base_url: str,
    temperature: float | None = None,
    reasoning_effort: str | None = None,
    timeout: int = 180,
    max_retries: int = 4,
) -> dict:
    url = base_url.rstrip("/") + "/chat/completions"
    body: dict = {
        "model": model,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "You output only valid JSON with no markdown fences."},
            {"role": "user", "content": prompt},
        ],
    }
    # Newer reasoning models (e.g. gpt-6-luna) reject non-default temperatures.
    if temperature is not None:
        body["temperature"] = temperature
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    encoded = json.dumps(body).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, data=encoded, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            _record_usage(data.get("usage"))
            content = data["choices"][0]["message"]["content"]
            return json.loads(content)
        except urllib.error.HTTPError as exc:
            # Bad requests (unsupported params, bad model id, auth) will never succeed on retry.
            if 400 <= exc.code < 500 and exc.code not in (408, 409, 429):
                detail = exc.read().decode("utf-8", "replace")[:500]
                raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc
            last_exc = exc
            time.sleep(min(30.0, (2.0 ** attempt) + random.uniform(0.2, 1.0)))
        except (urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError, KeyError, TimeoutError) as exc:
            last_exc = exc
            wait_s = min(20.0, (1.5 ** attempt) + random.uniform(0.2, 0.8))
            time.sleep(wait_s)
    raise RuntimeError(f"chat_json failed after {max_retries} attempts: {last_exc}")


def quality_gate_records_batched(
    records: list[dict],
    embed_model: str,
    min_cv_f1: float = 0.78,
    device: str = "cpu",
) -> list[dict]:
    """Batch-embed all texts once and fit 5-fold LinearSVC to gate & compute oracle (w*, b*)."""
    from sentence_transformers import SentenceTransformer

    text_prefix, _ = get_prefixes(embed_model)
    text_to_idx: dict[str, int] = {}
    all_texts: list[str] = []
    for rec in records:
        for txt in rec["positives"] + rec["hard_negatives"]:
            if txt not in text_to_idx:
                text_to_idx[txt] = len(all_texts)
                all_texts.append(txt)

    print(f"Batch-embedding {len(all_texts)} unique texts across {len(records)} tasks on {device}...")
    embedder = SentenceTransformer(embed_model, device=device)
    enc_inputs = [text_prefix + t for t in all_texts] if text_prefix else all_texts
    X_all = embedder.encode(
        enc_inputs,
        batch_size=256 if device == "cuda" else 128,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)

    kept: list[dict] = []
    cv_scores: list[float] = []
    for rec in records:
        p_idx = [text_to_idx[t] for t in rec["positives"]]
        h_idx = [text_to_idx[t] for t in rec["hard_negatives"]]
        n_splits = min(5, len(p_idx), len(h_idx))
        if n_splits < 3:
            continue

        X = np.vstack([X_all[p_idx], X_all[h_idx]])
        y = np.array([1] * len(p_idx) + [0] * len(h_idx), dtype=int)

        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        preds = np.zeros_like(y)
        for tr, va in skf.split(X, y):
            clf = LinearSVC(C=1.0, class_weight="balanced", dual="auto", max_iter=3000, random_state=42)
            clf.fit(X[tr], y[tr])
            preds[va] = clf.predict(X[va])

        cv_f1 = float(f1_score(y, preds, zero_division=0))
        cv_scores.append(cv_f1)
        if cv_f1 < min_cv_f1:
            continue

        full_clf = LinearSVC(C=1.0, class_weight="balanced", dual="auto", max_iter=3000, random_state=42)
        full_clf.fit(X, y)
        rec_out = dict(rec)
        rec_out["cv_f1"] = cv_f1
        rec_out["embed_model"] = embed_model
        rec_out["oracle_w"] = full_clf.coef_[0].astype(np.float32).tolist()
        rec_out["oracle_b"] = float(full_clf.intercept_[0])
        kept.append(rec_out)

    mean_f1 = float(np.mean(cv_scores)) if cv_scores else 0.0
    print(f"Quality gate complete: kept {len(kept)}/{len(records)} tasks (mean CV F1={mean_f1:.3f}, threshold={min_cv_f1})")
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate quality-gated synthetic tasks for instant-svm.")
    parser.add_argument("--output", type=Path, default=Path("data/synthetic_tasks.jsonl"))
    parser.add_argument("--gate-input", type=Path, default=None, help="Run batched quality-gate pass on an existing raw JSONL")
    parser.add_argument("--skip-quality-gate", action="store_true", help="Skip embedding quality gate during LLM generation")
    parser.add_argument("--embed-model", default="intfloat/e5-base-v2")
    parser.add_argument("--llm-model", default="gpt-6-luna")
    parser.add_argument("--temperature", type=float, default=None,
                        help="Sampling temperature; omitted by default (reasoning models only accept the default)")
    parser.add_argument("--reasoning-effort", default="low",
                        help="reasoning_effort for reasoning models (none/low/medium/high); pass '' to omit")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--num-tasks", type=int, default=100)
    parser.add_argument("--n-pos", type=int, default=24)
    parser.add_argument("--n-hneg", type=int, default=20)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--min-cv-f1", type=float, default=0.78)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()

    # Mode 1: Fast batched GPU/CPU quality-gate pass on an existing raw JSONL
    if args.gate_input is not None:
        raw_records = [
            json.loads(line)
            for line in args.gate_input.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        kept = quality_gate_records_batched(
            raw_records,
            embed_model=args.embed_model,
            min_cv_f1=args.min_cv_f1,
            device=args.device,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as fout:
            for rec in kept:
                fout.write(json.dumps(rec) + "\n")
        print(f"Wrote {len(kept)} gated tasks to {args.output}")
        return

    # Mode 2: Concurrent LLM generation
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise SystemExit("Set OPENAI_API_KEY (and optionally OPENAI_BASE_URL) to run synthetic generation.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    existing_ideas: set[str] = set()
    if args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                existing_ideas.add(json.loads(line).get("idea", "").lower().strip())
        print(f"Resuming: found {len(existing_ideas)} existing tasks in {args.output}")

    # 1. Brainstorm task ideas concurrently across all seed domains
    per_domain = max(3, int((args.num_tasks * 1.25) // len(SEED_DOMAINS)) + 2)
    print(f"Brainstorming ~{per_domain} task ideas across {len(SEED_DOMAINS)} domains ({args.llm_model})...")
    ideas: list[tuple[str, str]] = []
    seen_ideas = set(existing_ideas)

    llm_kwargs = dict(
        model=args.llm_model,
        api_key=api_key,
        base_url=args.base_url,
        temperature=args.temperature,
        reasoning_effort=args.reasoning_effort or None,
    )

    def fetch_ideas(domain: str) -> list[tuple[str, str]]:
        # Ask in chunks so each response stays short, showing earlier ideas to steer away from repeats.
        out: list[tuple[str, str]] = []
        local_seen: set[str] = set()
        stalls = 0
        while len(out) < per_domain and stalls < 3:
            n = min(IDEA_CHUNK, per_domain - len(out))
            prior = [i for _, i in out][-AVOID_LIST_MAX:]
            avoid = ""
            if prior:
                avoid = ("Already have these ideas; produce NEW ones that differ in concept, not just wording:\n"
                         + "\n".join(f"- {i}" for i in prior) + "\n\n")
            resp = chat_json(TASK_IDEA_PROMPT.format(n=n, domain=domain, avoid=avoid), **llm_kwargs)
            added = 0
            for idea in resp.get("ideas", []):
                if isinstance(idea, str) and len(idea.strip()) >= 10 and idea.strip().lower() not in local_seen:
                    local_seen.add(idea.strip().lower())
                    out.append((domain, idea.strip()))
                    added += 1
            stalls = stalls + 1 if added < max(1, n // 4) else 0
        return out

    with ThreadPoolExecutor(max_workers=min(args.workers, len(SEED_DOMAINS))) as pool:
        futs = {pool.submit(fetch_ideas, d): d for d in SEED_DOMAINS}
        for fut in as_completed(futs):
            dom = futs[fut]
            try:
                for d, idea in fut.result():
                    key = idea.lower()
                    if key not in seen_ideas:
                        seen_ideas.add(key)
                        ideas.append((d, idea))
            except Exception as exc:
                print(f"[warn] Idea generation failed for '{dom[:40]}': {exc}")

    random.shuffle(ideas)
    ideas = ideas[: args.num_tasks]
    print(f"Collected {len(ideas)} unique candidate task ideas. Generating examples with {args.workers} workers...")

    def generate_one(item: tuple[str, str]) -> dict | None:
        domain, idea = item
        resp = chat_json(
            TASK_DATA_PROMPT.format(idea=idea, n_pos=args.n_pos, n_hneg=args.n_hneg),
            **llm_kwargs,
        )
        descriptions = list(dict.fromkeys(
            s.strip() for s in resp.get("descriptions", []) if isinstance(s, str) and len(s.strip()) >= 4
        ))
        positives = list(dict.fromkeys(
            s.strip() for s in resp.get("positives", []) if isinstance(s, str) and len(s.strip()) >= 8
        ))
        hard_negatives = list(dict.fromkeys(
            s.strip() for s in resp.get("hard_negatives", []) if isinstance(s, str) and len(s.strip()) >= 8
        ))
        pos_set = set(p.lower() for p in positives)
        hard_negatives = [h for h in hard_negatives if h.lower() not in pos_set]
        if len(descriptions) < 3 or len(positives) < 10 or len(hard_negatives) < 8:
            return None
        return {
            "domain": domain,
            "idea": idea,
            "descriptions": descriptions,
            "positives": positives,
            "hard_negatives": hard_negatives,
            "llm_model": args.llm_model,
            "reasoning_effort": args.reasoning_effort or None,
        }

    t0 = time.perf_counter()
    write_lock = threading.Lock()
    done_count = 0
    saved_records: list[dict] = []

    raw_path = args.output if args.skip_quality_gate else args.output.with_suffix(".raw.jsonl")
    with raw_path.open("a", encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(generate_one, it) for it in ideas]
            for fut in as_completed(futs):
                done_count += 1
                try:
                    rec = fut.result()
                except Exception as exc:
                    if done_count <= 5 or done_count % 50 == 0:
                        print(f"[{done_count}/{len(ideas)}] error: {exc}")
                    continue
                if rec is None:
                    continue
                with write_lock:
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    saved_records.append(rec)
                if done_count % 25 == 0 or done_count == len(ideas):
                    dt = time.perf_counter() - t0
                    rate = done_count / max(dt, 1e-6)
                    print(f"[{done_count}/{len(ideas)}] valid={len(saved_records)} | {dt:.1f}s ({rate:.1f} tasks/s) | usage={USAGE}")

    print(f"LLM usage: {USAGE}")
    if not args.skip_quality_gate:
        kept = quality_gate_records_batched(
            saved_records,
            embed_model=args.embed_model,
            min_cv_f1=args.min_cv_f1,
            device=args.device,
        )
        with args.output.open("w", encoding="utf-8") as fout:
            for rec in kept:
                fout.write(json.dumps(rec) + "\n")
        print(f"Done! Wrote {len(kept)} quality-gated tasks to {args.output}")
    else:
        print(f"Done! Wrote {len(saved_records)} raw tasks to {raw_path} (run --gate-input on GPU to quality-gate)")


if __name__ == "__main__":
    main()
