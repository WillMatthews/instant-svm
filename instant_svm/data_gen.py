"""Synthetic task & adversarial hard-negative data engine for instant-svm.

Generates diverse binary classification tasks via any OpenAI-compatible chat API
(OpenAI, OpenRouter, local vLLM, Ollama, etc.), then quality-gates each task by
fitting a real LinearSVC on the frozen text embeddings and rejecting noisy tasks.

Example usage (when ready to scale to 5k-20k tasks):
    export OPENAI_API_KEY=...
    # Optional for local vLLM / Ollama / OpenRouter:
    # export OPENAI_BASE_URL=http://localhost:8000/v1
    uv run python -m instant_svm.data_gen \
        --output data/synthetic_tasks.jsonl \
        --embed-model BAAI/bge-base-en-v1.5 \
        --llm-model gpt-4o-mini \
        --num-tasks 500
"""

from __future__ import annotations

import os

# Keep CPU-only by default unless user explicitly passes --device cuda
if "--device" not in " ".join(os.sys.argv):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import argparse
import json
import random
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

from benchmark_separability import get_prefixes

SEED_DOMAINS = [
    "workplace communication & calendar logistics",
    "emotions, tone, sarcasm, and interpersonal sentiment",
    "software engineering, bugs, outages, and devops",
    "customer support, refunds, billing, and shipping",
    "personal finance, banking, fraud, and investing",
    "health, medical symptoms, fitness, and appointments",
    "travel, flights, hotels, and transit disruptions",
    "legal contracts, compliance, privacy, and HR",
    "e-commerce product reviews, complaints, and praise",
    "sales leads, negotiation, pricing objections, and churn signals",
    "education, tutoring questions, and academic writing",
    "content moderation, spam, phishing, and manipulation",
    "home maintenance, errands, cooking, and daily life",
    "news, politics, economics, and science claims",
    "social media posts, humor, irony, and opinions",
]

TASK_IDEA_PROMPT = """Generate {n} diverse, concrete binary text-detection task ideas in the domain: "{domain}".
Mix simple concepts (e.g., an emotion or topic), specific intents (e.g., requesting a refund, rescheduling a call),
disjunctive rules (e.g., "arranging, moving, or cancelling X"), and pragmatic/stylistic detectors (e.g., passive-aggressive tone, expressing doubt, making a promise).

Return STRICT JSON:
{{"ideas": ["short clear description of task 1", ...]}}
"""

TASK_DATA_PROMPT = """You are creating high-quality training data for a binary text detector:
Task: "{idea}"

Produce STRICT JSON with:
1. "descriptions": 6 varied natural-language ways a user might describe this detector (imperative, question, short label, detailed rule, casual phrasing).
2. "positives": {n_pos} diverse, natural texts that clearly match the task. Vary length, phrasing, and vocabulary—do NOT repeat the same keywords in every example.
3. "hard_negatives": {n_hneg} adversarial near-miss texts that do NOT match the task, specifically designed to trick a keyword or topic matcher:
   - Same topic/vocabulary but opposite intent or sentiment
   - Negations ("not ...", "no need to ...")
   - Talking ABOUT the concept in the abstract or past tense instead of exhibiting it
   - Sarcasm or adjacent intents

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
    temperature: float = 0.8,
    timeout: int = 90,
) -> dict:
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "You output only valid JSON with no markdown fences."},
            {"role": "user", "content": prompt},
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    return json.loads(content)


def quality_gate_task(
    embedder: SentenceTransformer,
    positives: list[str],
    hard_negatives: list[str],
    text_prefix: str = "",
    min_cv_f1: float = 0.78,
) -> tuple[bool, float, list[float], float]:
    """Fit a 5-fold LinearSVC to verify the synthetic task is cleanly separable."""
    texts = positives + hard_negatives
    enc_texts = [text_prefix + t for t in texts] if text_prefix else texts
    y = np.array([1] * len(positives) + [0] * len(hard_negatives), dtype=int)
    X = embedder.encode(enc_texts, normalize_embeddings=True, show_progress_bar=False)

    n_splits = min(5, len(positives), len(hard_negatives))
    if n_splits < 3:
        return False, 0.0, [], 0.0

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    preds = np.zeros_like(y)
    for tr, va in skf.split(X, y):
        clf = LinearSVC(C=1.0, class_weight="balanced", dual="auto", max_iter=3000, random_state=42)
        clf.fit(X[tr], y[tr])
        preds[va] = clf.predict(X[va])

    cv_f1 = float(f1_score(y, preds, zero_division=0))
    full_clf = LinearSVC(C=1.0, class_weight="balanced", dual="auto", max_iter=3000, random_state=42)
    full_clf.fit(X, y)
    w_star = full_clf.coef_[0].astype(np.float32).tolist()
    b_star = float(full_clf.intercept_[0])
    return (cv_f1 >= min_cv_f1), cv_f1, w_star, b_star


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate quality-gated synthetic tasks for instant-svm.")
    parser.add_argument("--output", type=Path, default=Path("data/synthetic_tasks.jsonl"))
    parser.add_argument("--embed-model", default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--llm-model", default="gpt-4o-mini")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--num-tasks", type=int, default=100)
    parser.add_argument("--n-pos", type=int, default=30)
    parser.add_argument("--n-hneg", type=int, default=25)
    parser.add_argument("--min-cv-f1", type=float, default=0.78)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise SystemExit("Set OPENAI_API_KEY (and optionally OPENAI_BASE_URL) to run synthetic generation.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    existing_ideas: set[str] = set()
    if args.output.exists():
        for line in args.output.read_text().splitlines():
            if line.strip():
                existing_ideas.add(json.loads(line).get("idea", "").lower())
        print(f"Resuming: found {len(existing_ideas)} existing tasks in {args.output}")

    embedder = SentenceTransformer(args.embed_model, device=args.device)
    text_prefix, _ = get_prefixes(args.embed_model)

    # 1. Brainstorm task ideas across domains
    ideas: list[tuple[str, str]] = []
    per_domain = max(2, (args.num_tasks // len(SEED_DOMAINS)) + 2)
    for domain in SEED_DOMAINS:
        try:
            resp = chat_json(
                TASK_IDEA_PROMPT.format(n=per_domain, domain=domain),
                model=args.llm_model,
                api_key=api_key,
                base_url=args.base_url,
            )
            for idea in resp.get("ideas", []):
                if isinstance(idea, str) and idea.lower() not in existing_ideas:
                    ideas.append((domain, idea.strip()))
        except (urllib.error.URLError, json.JSONDecodeError, KeyError) as exc:
            print(f"[warn] Idea generation failed for '{domain}': {exc}")

    random.shuffle(ideas)
    ideas = ideas[: args.num_tasks]
    print(f"Generating data for {len(ideas)} candidate tasks...")

    kept = 0
    with args.output.open("a", encoding="utf-8") as fout:
        for idx, (domain, idea) in enumerate(ideas, 1):
            t0 = time.perf_counter()
            try:
                resp = chat_json(
                    TASK_DATA_PROMPT.format(idea=idea, n_pos=args.n_pos, n_hneg=args.n_hneg),
                    model=args.llm_model,
                    api_key=api_key,
                    base_url=args.base_url,
                )
                descriptions = [s.strip() for s in resp.get("descriptions", []) if isinstance(s, str) and s.strip()]
                positives = list(dict.fromkeys(s.strip() for s in resp.get("positives", []) if isinstance(s, str) and s.strip()))
                hard_negatives = list(dict.fromkeys(s.strip() for s in resp.get("hard_negatives", []) if isinstance(s, str) and s.strip()))
            except (urllib.error.URLError, json.JSONDecodeError, KeyError) as exc:
                print(f"[{idx}/{len(ideas)}] API/parse error for '{idea[:50]}': {exc}")
                continue

            if len(descriptions) < 2 or len(positives) < 10 or len(hard_negatives) < 10:
                print(f"[{idx}/{len(ideas)}] Skipped (too few examples): {idea[:50]}")
                continue

            ok, cv_f1, w_star, b_star = quality_gate_task(
                embedder, positives, hard_negatives, text_prefix=text_prefix, min_cv_f1=args.min_cv_f1
            )
            dt = time.perf_counter() - t0
            status = "KEEP" if ok else "DROP"
            print(f"[{idx}/{len(ideas)}] {status} (CV F1={cv_f1:.3f}, {dt:.1f}s): {idea[:65]}")
            if not ok:
                continue

            record = {
                "domain": domain,
                "idea": idea,
                "descriptions": descriptions,
                "positives": positives,
                "hard_negatives": hard_negatives,
                "cv_f1": cv_f1,
                "embed_model": args.embed_model,
                "oracle_w": w_star,
                "oracle_b": b_star,
            }
            fout.write(json.dumps(record) + "\n")
            fout.flush()
            kept += 1

    print(f"Done! Kept {kept}/{len(ideas)} quality-gated tasks in {args.output}")


if __name__ == "__main__":
    main()
