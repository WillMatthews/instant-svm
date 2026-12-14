"""Build a multi-task pre-embedded dataset with automatic hard-negative mining.

Pulls public Parquet-backed HuggingFace datasets with ~250+ distinct intents,
emotions, and topics, precomputes frozen text embeddings once, mines nearest-class
hard negatives, and enforces strict zero-shot holdouts (including excluding any
classes overlapping our 5 curated `tasks_data.py` benchmark tasks).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.svm import LinearSVC

from instant_svm.composition import split_indices, training_records

# Classes explicitly excluded from training so `tasks_data.py` is 100% zero-shot OOD.
OOD_EXCLUDED_SLUGS = {
    # Overlaps `happy`
    "joy",
    "excitement",
    "optimism",
    "amusement",
    "pride",
    "relief",
    "gratitude",
    "love",
    # Overlaps `meeting_logistics`
    "schedule_meeting",
    "meeting_schedule",
    "calendar",
    "calendar_set",
    "calendar_remove",
    "calendar_query",
    "cancel_reservation",
    # Overlaps `bug_report` / `urgency` / `action_request`
    "alarm",
    "reminder",
    "reminder_update",
}

EMOTION_ADJECTIVES = {
    "admiration": "admiring or impressed",
    "amusement": "amused or entertained",
    "anger": "angry or furious",
    "annoyance": "annoyed or irritated",
    "approval": "approving or supportive",
    "caring": "caring or compassionate",
    "confusion": "confused or uncertain",
    "curiosity": "curious or inquisitive",
    "desire": "wanting or longing for something",
    "disappointment": "disappointed or let down",
    "disapproval": "disapproving or critical",
    "disgust": "disgusted or repulsed",
    "embarrassment": "embarrassed or ashamed",
    "excitement": "excited or thrilled",
    "fear": "afraid, worried, or scared",
    "gratitude": "grateful or thankful",
    "grief": "grieving or deeply sad",
    "joy": "joyful or happy",
    "love": "loving or affectionate",
    "nervousness": "nervous or anxious",
    "optimism": "optimistic or hopeful",
    "pride": "proud",
    "realization": "having a sudden realization",
    "relief": "relieved",
    "remorse": "remorseful, apologetic, or guilty",
    "sadness": "sad or downhearted",
    "surprise": "surprised or shocked",
}

INTENT_TEMPLATES = [
    "Detect when a piece of text is about {phrase}",
    "Detect when someone is talking about {phrase}",
    "Identify messages related to {phrase}",
    "Classify whether a text involves {phrase}",
    "Detect a user intent regarding {phrase}",
    "Is this text about {phrase}?",
    "Flag messages where the user asks about or mentions {phrase}",
    "Text concerning {phrase}",
    "{phrase}",
]

EMOTION_TEMPLATES = [
    "Detect when a piece of text expresses {phrase}",
    "Detect when a piece of text sounds {adj}",
    "Identify messages where the speaker feels {adj} or shows {phrase}",
    "Classify text conveying {phrase}",
    "Is the author expressing {phrase} or feeling {adj}?",
    "Detect {phrase} in a message",
    "{phrase} ({adj})",
]

TOPIC_TEMPLATES = [
    "Detect when a piece of text is about {phrase}",
    "Identify text whose main topic is {phrase}",
    "Classify articles or passages describing {phrase}",
    "Is this passage about {phrase}?",
    "Topic: {phrase}",
    "{phrase}",
]

DISJUNCTION_TEMPLATES = [
    "Detect when a piece of text is about {joined}",
    "Detect when a message talks about {joined}",
    "Identify text involving {joined}",
    "Flag any message related to {joined}",
    "Is this text about {joined}?",
]

NEGATION_TEMPLATES = [
    "Detect when a piece of text is NOT about {phrase}",
    "Identify messages unrelated to {phrase}",
    "Detect text that does not involve {phrase}",
]


def slug_to_phrase(slug: str) -> str:
    phrase = re.sub(r"[_\-/]+", " ", slug).strip().lower()
    phrase = re.sub(r"\s+", " ", phrase)
    return phrase


def build_descriptions(slug: str, kind: str) -> list[str]:
    phrase = slug_to_phrase(slug)
    if kind == "emotion":
        adj = EMOTION_ADJECTIVES.get(slug.lower(), phrase)
        return [t.format(phrase=phrase, adj=adj) for t in EMOTION_TEMPLATES]
    if kind == "topic":
        return [t.format(phrase=phrase) for t in TOPIC_TEMPLATES]
    return [t.format(phrase=phrase) for t in INTENT_TEMPLATES]


@dataclass
class PreEmbeddedTask:
    task_id: str
    source: str
    kind: str
    phrase: str
    descriptions: list[str]
    pos_indices: np.ndarray  # indices into global embedding matrix X
    hard_neg_indices: np.ndarray  # mined cosine-nearest negatives from other tasks
    oracle_w: np.ndarray  # fitted LinearSVC normal vector (D,)
    oracle_b: float
    family_id: str | None = None


@dataclass
class MultiTaskBundle:
    embed_model: str
    text_prefix: str
    embeddings: np.ndarray  # (N_total, D) float32 L2-normalized
    train_tasks: list[PreEmbeddedTask]
    val_tasks: list[PreEmbeddedTask]
    train_pool_indices: np.ndarray  # all text indices belonging to train_tasks (for easy negatives)
    val_pool_indices: np.ndarray


def _collect_raw_tasks(max_per_class: int = 120, seed: int = 42) -> list[dict]:
    """Load multiple public Parquet datasets and group examples by class."""
    rng = random.Random(seed)
    raw_tasks: list[dict] = []

    def add_grouped(source: str, kind: str, grouped: dict[str, list[str]], min_examples: int = 25) -> None:
        added = 0
        for slug, texts in sorted(grouped.items()):
            low = slug.lower().strip()
            if low in ("oos", "neutral", "other", "none", "unknown"):
                continue
            unique = list(dict.fromkeys(t.strip() for t in texts if isinstance(t, str) and len(t.strip()) >= 8))
            if len(unique) < min_examples:
                continue
            rng.shuffle(unique)
            raw_tasks.append({
                "task_id": f"{source}:{low}",
                "slug": low,
                "source": source,
                "kind": kind,
                "phrase": slug_to_phrase(low),
                "descriptions": build_descriptions(low, kind),
                "texts": unique[:max_per_class],
            })
            added += 1
        print(f"  [{source}] loaded {added} tasks")

    # 1. CLINC-OOS (150 everyday intents)
    try:
        ds = load_dataset("clinc/clinc_oos", "plus")
        label_names = ds["train"].features["intent"].names
        grouped: dict[str, list[str]] = {}
        for split in ("train", "validation", "test"):
            for row in ds[split]:
                grouped.setdefault(label_names[row["intent"]], []).append(row["text"])
        add_grouped("clinc", "intent", grouped)
    except Exception as exc:
        print(f"  [clinc] skipped ({exc})")

    # 2. Banking77 (77 fine-grained support/banking intents)
    try:
        ds = load_dataset("mteb/banking77")
        grouped = {}
        for split in ("train", "test"):
            if split not in ds:
                continue
            for row in ds[split]:
                slug = str(row.get("label_text", row["label"]))
                grouped.setdefault(slug, []).append(row["text"])
        add_grouped("banking77", "intent", grouped)
    except Exception as exc:
        print(f"  [banking77] skipped ({exc})")

    # 3. GoEmotions simplified (27 emotions, excluding neutral)
    try:
        ds = load_dataset("google-research-datasets/go_emotions", "simplified")
        label_names = ds["train"].features["labels"].feature.names
        grouped = {}
        for split in ("train", "validation", "test"):
            for row in ds[split]:
                for lbl in row["labels"]:
                    grouped.setdefault(label_names[lbl], []).append(row["text"])
        add_grouped("go_emotions", "emotion", grouped, min_examples=40)
    except Exception as exc:
        print(f"  [go_emotions] skipped ({exc})")

    # 4. Amazon MASSIVE intent (60 diverse assistant intents, English)
    try:
        ds = load_dataset("mteb/amazon_massive_intent", "en")
        grouped = {}
        for split in ("train", "validation", "test"):
            if split not in ds:
                continue
            for row in ds[split]:
                slug = str(row.get("label_text", row["label"]))
                grouped.setdefault(slug, []).append(row["text"])
        add_grouped("massive", "intent", grouped)
    except Exception as exc:
        print(f"  [massive] skipped ({exc})")

    # 5. DBpedia-14 (14 encyclopedia topics)
    try:
        ds = load_dataset("fancyzhx/dbpedia_14")
        label_names = ds["train"].features["label"].names
        grouped = {}
        # Subsample streaming-style by slicing to stay fast on CPU
        for row in ds["train"].shuffle(seed=seed).select(range(min(6000, len(ds["train"])))):
            text = f"{row['title']}: {row['content'][:280]}"
            grouped.setdefault(label_names[row["label"]], []).append(text)
        add_grouped("dbpedia14", "topic", grouped)
    except Exception as exc:
        print(f"  [dbpedia14] skipped ({exc})")

    return raw_tasks


def _mine_and_finalize(
    tasks_raw: list[dict],
    X: np.ndarray,
    pos_idx_map: dict[str, np.ndarray],
    pool_indices: np.ndarray,
    hard_neg_count: int = 120,
    seed: int = 42,
) -> list[PreEmbeddedTask]:
    """Mine cosine-nearest hard negatives within the split and fit oracle LinearSVCs."""
    rng = np.random.default_rng(seed)
    pool_X = X[pool_indices]
    finalized: list[PreEmbeddedTask] = []

    for item in tasks_raw:
        tid = item["task_id"]
        pos_idx = pos_idx_map[tid]
        pos_set = set(pos_idx.tolist())
        centroid = X[pos_idx].mean(axis=0)
        centroid /= np.linalg.norm(centroid) + 1e-12

        # Score all texts in this split's pool by cosine similarity to the task centroid
        sims = pool_X @ centroid
        order = np.argsort(-sims)
        hard_negs = []
        for rank_i in order:
            gidx = int(pool_indices[rank_i])
            if gidx not in pos_set:
                hard_negs.append(gidx)
                if len(hard_negs) >= hard_neg_count:
                    break
        hard_neg_arr = np.array(hard_negs, dtype=np.int64)

        # Fit an oracle LinearSVC on positives vs (hard_negs + random easy_negs)
        easy_candidates = [int(i) for i in pool_indices if int(i) not in pos_set]
        n_easy = min(len(pos_idx), len(easy_candidates))
        easy_sample = rng.choice(easy_candidates, size=n_easy, replace=False) if n_easy > 0 else np.array([], dtype=np.int64)
        neg_for_svm = np.unique(np.concatenate([hard_neg_arr[: len(pos_idx)], easy_sample]))

        X_svm = np.vstack([X[pos_idx], X[neg_for_svm]])
        y_svm = np.concatenate([np.ones(len(pos_idx), dtype=int), np.zeros(len(neg_for_svm), dtype=int)])
        clf = LinearSVC(C=1.0, class_weight="balanced", dual="auto", max_iter=3000, random_state=42)
        clf.fit(X_svm, y_svm)

        finalized.append(
            PreEmbeddedTask(
                task_id=tid,
                source=item["source"],
                kind=item["kind"],
                phrase=item["phrase"],
                descriptions=item["descriptions"],
                pos_indices=pos_idx,
                hard_neg_indices=hard_neg_arr,
                oracle_w=clf.coef_[0].astype(np.float32),
                oracle_b=float(clf.intercept_[0]),
            )
        )
    return finalized


def load_or_build_multitask_bundle(
    embed_model: str,
    text_prefix: str = "",
    cache_dir: Path = Path(".cache_multitask"),
    max_per_class: int = 100,
    val_fraction: float = 0.2,
    device: str = "cpu",
    seed: int = 42,
) -> MultiTaskBundle:
    """Build or load cached pre-embedded multi-task training/validation bundle."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(f"{embed_model}|{text_prefix}|{max_per_class}|{val_fraction}|{seed}".encode()).hexdigest()[:12]
    emb_path = cache_dir / f"bundle_{key}.npz"
    meta_path = cache_dir / f"bundle_{key}.json"

    if emb_path.exists() and meta_path.exists():
        print(f"Loading cached multi-task bundle from {emb_path}...")
        npz = np.load(emb_path)
        meta = json.loads(meta_path.read_text())

        def unpack(items: list[dict], prefix: str) -> list[PreEmbeddedTask]:
            out = []
            for i, it in enumerate(items):
                out.append(
                    PreEmbeddedTask(
                        task_id=it["task_id"],
                        source=it["source"],
                        kind=it["kind"],
                        phrase=it["phrase"],
                        descriptions=it["descriptions"],
                        pos_indices=npz[f"{prefix}_{i}_pos"],
                        hard_neg_indices=npz[f"{prefix}_{i}_hneg"],
                        oracle_w=npz[f"{prefix}_{i}_w"],
                        oracle_b=float(it["oracle_b"]),
                    )
                )
            return out

        return MultiTaskBundle(
            embed_model=meta["embed_model"],
            text_prefix=meta["text_prefix"],
            embeddings=npz["embeddings"],
            train_tasks=unpack(meta["train_tasks"], "tr"),
            val_tasks=unpack(meta["val_tasks"], "va"),
            train_pool_indices=npz["train_pool_indices"],
            val_pool_indices=npz["val_pool_indices"],
        )

    print("Collecting public multi-task datasets from HuggingFace...")
    raw_tasks = _collect_raw_tasks(max_per_class=max_per_class, seed=seed)
    if not raw_tasks:
        raise RuntimeError("No public datasets could be loaded.")

    # Separate OOD-excluded tasks (never put in train!) and hold out val_fraction of remaining tasks
    eligible = [t for t in raw_tasks if t["slug"] not in OOD_EXCLUDED_SLUGS]
    excluded = [t for t in raw_tasks if t["slug"] in OOD_EXCLUDED_SLUGS]
    print(f"Total tasks: {len(raw_tasks)} | Excluded for OOD hygiene: {len(excluded)} | Eligible: {len(eligible)}")

    rng = random.Random(seed)
    rng.shuffle(eligible)
    n_val = max(10, int(len(eligible) * val_fraction))
    val_raw = eligible[:n_val]
    train_raw = eligible[n_val:]
    print(f"Split: {len(train_raw)} train tasks, {len(val_raw)} strictly unseen val tasks")

    # Deduplicate texts into a single embedding table
    text_to_idx: dict[str, int] = {}
    all_texts: list[str] = []
    pos_idx_map: dict[str, np.ndarray] = {}
    for t in train_raw + val_raw:
        idxs = []
        for txt in t["texts"]:
            if txt not in text_to_idx:
                text_to_idx[txt] = len(all_texts)
                all_texts.append(txt)
            idxs.append(text_to_idx[txt])
        pos_idx_map[t["task_id"]] = np.array(sorted(set(idxs)), dtype=np.int64)

    print(f"Embedding {len(all_texts)} unique texts with {embed_model} on {device}...")
    embedder = SentenceTransformer(embed_model, device=device)
    enc_inputs = [text_prefix + txt for txt in all_texts] if text_prefix else all_texts
    X = embedder.encode(
        enc_inputs,
        batch_size=128,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)

    train_pool = np.unique(np.concatenate([pos_idx_map[t["task_id"]] for t in train_raw]))
    val_pool = np.unique(np.concatenate([pos_idx_map[t["task_id"]] for t in val_raw]))

    print("Mining semantic hard negatives & fitting oracle LinearSVCs...")
    train_tasks = _mine_and_finalize(train_raw, X, pos_idx_map, train_pool, seed=seed)
    val_tasks = _mine_and_finalize(val_raw, X, pos_idx_map, val_pool, seed=seed + 1)

    # Save to cache
    arrays: dict[str, np.ndarray] = {
        "embeddings": X,
        "train_pool_indices": train_pool,
        "val_pool_indices": val_pool,
    }
    meta = {
        "embed_model": embed_model,
        "text_prefix": text_prefix,
        "train_tasks": [],
        "val_tasks": [],
    }
    for prefix, tlist, mkey in (("tr", train_tasks, "train_tasks"), ("va", val_tasks, "val_tasks")):
        for i, task in enumerate(tlist):
            arrays[f"{prefix}_{i}_pos"] = task.pos_indices
            arrays[f"{prefix}_{i}_hneg"] = task.hard_neg_indices
            arrays[f"{prefix}_{i}_w"] = task.oracle_w
            meta[mkey].append({
                "task_id": task.task_id,
                "source": task.source,
                "kind": task.kind,
                "phrase": task.phrase,
                "descriptions": task.descriptions,
                "oracle_b": task.oracle_b,
            })

    np.savez_compressed(emb_path, **arrays)
    meta_path.write_text(json.dumps(meta))
    print(f"Cached bundle to {emb_path}")

    return MultiTaskBundle(
        embed_model=embed_model,
        text_prefix=text_prefix,
        embeddings=X,
        train_tasks=train_tasks,
        val_tasks=val_tasks,
        train_pool_indices=train_pool,
        val_pool_indices=val_pool,
    )


def _index_synthetic(records: list[dict], jsonl_path: Path) -> tuple[list[str], list[dict]]:
    # Deduplicate all texts across positives and explicit adversarial hard negatives
    text_to_idx: dict[str, int] = {}
    all_texts: list[str] = []
    indexed_records: list[dict] = []

    for idx, rec in enumerate(records):
        descs = [d.strip() for d in rec.get("descriptions", []) if isinstance(d, str) and d.strip()]
        pos = [t.strip() for t in rec.get("positives", []) if isinstance(t, str) and t.strip()]
        hneg = [t.strip() for t in rec.get("hard_negatives", []) if isinstance(t, str) and t.strip()]
        if not descs or len(pos) < 4 or len(hneg) < 4:
            continue

        pos_ids = []
        for txt in pos:
            if txt not in text_to_idx:
                text_to_idx[txt] = len(all_texts)
                all_texts.append(txt)
            pos_ids.append(text_to_idx[txt])

        hneg_ids = []
        pos_set = set(pos_ids)
        for txt in hneg:
            if txt not in text_to_idx:
                text_to_idx[txt] = len(all_texts)
                all_texts.append(txt)
            tid = text_to_idx[txt]
            if tid not in pos_set:
                hneg_ids.append(tid)

        if not hneg_ids:
            continue

        indexed_records.append({
            "task_id": f"synth:{idx}",
            "source": "synthetic",
            "family_id": rec.get("family_id"),
            "kind": rec.get("domain", "synthetic"),
            "phrase": rec.get("idea", descs[0]).strip(),
            "descriptions": descs,
            "pos_indices": np.array(sorted(set(pos_ids)), dtype=np.int64),
            "hard_neg_indices": np.array(sorted(set(hneg_ids)), dtype=np.int64),
            "saved_embed_model": rec.get("embed_model", ""),
            "saved_oracle_w": rec.get("oracle_w"),
            "saved_oracle_b": rec.get("oracle_b"),
        })

    if not indexed_records:
        raise ValueError(f"No valid synthetic tasks after filtering in {jsonl_path}")

    return all_texts, indexed_records


def synthetic_splits(jsonl: Path, seed: int = 42, val_fraction: float = 0.1) -> tuple[list[dict], list[dict]]:
    """Reproduce the student split and text ordering without embedding the corpus."""
    records = training_records([json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()])
    texts, indexed = _index_synthetic(records, jsonl)
    train, val = split_indices([r["family_id"] for r in indexed], seed, val_fraction)

    def unpack(r):
        return {
            "task_id": r["task_id"], "idea": r["phrase"], "family_id": r["family_id"],
            "descriptions": r["descriptions"],
            "positives": [texts[i] for i in r["pos_indices"]],
            "hard_negatives": [texts[i] for i in r["hard_neg_indices"]],
        }

    return [unpack(indexed[i]) for i in train], [unpack(indexed[i]) for i in val]


def load_or_build_synthetic_bundle(
    jsonl_path: Path,
    embed_model: str,
    text_prefix: str = "",
    cache_dir: Path = Path(".cache_multitask"),
    val_fraction: float = 0.1,
    device: str = "cpu",
    seed: int = 42,
) -> MultiTaskBundle:
    """Load synthetic JSONL tasks (from `data_gen.py`), pre-embed & cache them."""
    jsonl_path = Path(jsonl_path)
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Synthetic JSONL not found: {jsonl_path}")

    records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Tasks reserved for the phrasing-robustness eval (instant_svm/eval_phrasing.py) must never be trained on.
    n_all = len(records)
    records = training_records(records)
    if len(records) != n_all:
        print(f"Excluding {n_all - len(records)} held-out phrasing-eval tasks from synthetic training data")
    if not records:
        raise ValueError(f"No task records found in {jsonl_path}")

    stat = jsonl_path.stat()
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(
        f"synth|{jsonl_path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}|{embed_model}|{text_prefix}|{val_fraction}|{seed}".encode()
    ).hexdigest()[:12]
    if any(r.get("family_id") is not None for r in records):
        key += "_families"
    emb_path = cache_dir / f"synth_{key}.npz"
    meta_path = cache_dir / f"synth_{key}.json"

    if emb_path.exists() and meta_path.exists():
        print(f"Loading cached synthetic bundle from {emb_path}...")
        npz = np.load(emb_path)
        meta = json.loads(meta_path.read_text())

        def unpack(items: list[dict], prefix: str) -> list[PreEmbeddedTask]:
            if not items:
                return []
            # New caches use five arrays per split, avoiding three ZIP entries
            # and three decompressions for every task. Read legacy caches too.
            packed = f"{prefix}_weights" in npz
            if packed:
                weights = npz[f"{prefix}_weights"]
                pos = np.split(npz[f"{prefix}_pos"], npz[f"{prefix}_pos_offsets"])
                hard = np.split(npz[f"{prefix}_hard"], npz[f"{prefix}_hard_offsets"])
            return [
                PreEmbeddedTask(
                    task_id=it["task_id"],
                    source=it["source"],
                    kind=it["kind"],
                    phrase=it["phrase"],
                    family_id=it.get("family_id"),
                    descriptions=it["descriptions"],
                    pos_indices=pos[i] if packed else npz[f"{prefix}_{i}_pos"],
                    hard_neg_indices=hard[i] if packed else npz[f"{prefix}_{i}_hneg"],
                    oracle_w=weights[i] if packed else npz[f"{prefix}_{i}_w"],
                    oracle_b=float(it["oracle_b"]),
                )
                for i, it in enumerate(items)
            ]

        return MultiTaskBundle(
            embed_model=meta["embed_model"],
            text_prefix=meta["text_prefix"],
            embeddings=npz["embeddings"],
            train_tasks=unpack(meta["train_tasks"], "tr"),
            val_tasks=unpack(meta["val_tasks"], "va"),
            train_pool_indices=npz["train_pool_indices"],
            val_pool_indices=npz["val_pool_indices"],
        )

    all_texts, indexed_records = _index_synthetic(records, jsonl_path)
    print(f"Embedding {len(all_texts)} unique synthetic texts ({len(indexed_records)} tasks) with {embed_model}...")
    embedder = SentenceTransformer(embed_model, device=device)
    enc_inputs = [text_prefix + txt for txt in all_texts] if text_prefix else all_texts
    X = embedder.encode(
        enc_inputs,
        batch_size=128,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)

    final_tasks: list[PreEmbeddedTask] = []
    for item in indexed_records:
        pos_idx = item["pos_indices"]
        hneg_idx = item["hard_neg_indices"]
        if (
            item["saved_embed_model"] == embed_model
            and item["saved_oracle_w"] is not None
            and len(item["saved_oracle_w"]) == X.shape[1]
        ):
            w_star = np.asarray(item["saved_oracle_w"], dtype=np.float32)
            b_star = float(item["saved_oracle_b"])
        else:
            X_svm = np.vstack([X[pos_idx], X[hneg_idx]])
            y_svm = np.concatenate([np.ones(len(pos_idx), dtype=int), np.zeros(len(hneg_idx), dtype=int)])
            clf = LinearSVC(C=1.0, class_weight="balanced", dual="auto", max_iter=3000, random_state=42)
            clf.fit(X_svm, y_svm)
            w_star = clf.coef_[0].astype(np.float32)
            b_star = float(clf.intercept_[0])

        final_tasks.append(
            PreEmbeddedTask(
                task_id=item["task_id"],
                source=item["source"],
                kind=item["kind"],
                phrase=item["phrase"],
                family_id=item["family_id"],
                descriptions=item["descriptions"],
                pos_indices=pos_idx,
                hard_neg_indices=hneg_idx,
                oracle_w=w_star,
                oracle_b=b_star,
            )
        )

    train_ids, val_ids = split_indices([t.family_id for t in final_tasks], seed, val_fraction)
    train_tasks = [final_tasks[i] for i in train_ids]
    val_tasks = [final_tasks[i] for i in val_ids]

    train_pool = np.unique(
        np.concatenate([np.concatenate([t.pos_indices, t.hard_neg_indices]) for t in train_tasks])
    )
    val_pool = (
        np.unique(np.concatenate([np.concatenate([t.pos_indices, t.hard_neg_indices]) for t in val_tasks]))
        if val_tasks
        else train_pool.copy()
    )

    arrays: dict[str, np.ndarray] = {
        "embeddings": X,
        "train_pool_indices": train_pool,
        "val_pool_indices": val_pool,
    }
    meta = {
        "embed_model": embed_model,
        "text_prefix": text_prefix,
        "train_tasks": [],
        "val_tasks": [],
    }
    for prefix, tlist, mkey in (("tr", train_tasks, "train_tasks"), ("va", val_tasks, "val_tasks")):
        if not tlist:
            continue
        arrays[f"{prefix}_weights"] = np.stack([t.oracle_w for t in tlist])
        for field, attr in (("pos", "pos_indices"), ("hard", "hard_neg_indices")):
            parts = [getattr(t, attr) for t in tlist]
            arrays[f"{prefix}_{field}"] = np.concatenate(parts)
            arrays[f"{prefix}_{field}_offsets"] = np.cumsum([len(part) for part in parts[:-1]], dtype=np.int64)
        for task in tlist:
            meta[mkey].append({
                "task_id": task.task_id,
                "source": task.source,
                "kind": task.kind,
                "phrase": task.phrase,
                "family_id": task.family_id,
                "descriptions": task.descriptions,
                "oracle_b": task.oracle_b,
            })

    np.savez_compressed(emb_path, **arrays)
    meta_path.write_text(json.dumps(meta))
    print(f"Cached synthetic bundle ({len(train_tasks)} train, {len(val_tasks)} val) to {emb_path}")

    return MultiTaskBundle(
        embed_model=embed_model,
        text_prefix=text_prefix,
        embeddings=X,
        train_tasks=train_tasks,
        val_tasks=val_tasks,
        train_pool_indices=train_pool,
        val_pool_indices=val_pool,
    )


def merge_bundles(a: MultiTaskBundle, b: MultiTaskBundle) -> MultiTaskBundle:
    """Merge two pre-embedded MultiTaskBundles sharing the same frozen embed_model."""
    if a.embed_model != b.embed_model:
        raise ValueError(f"Cannot merge different embed models: {a.embed_model} vs {b.embed_model}")
    offset = len(a.embeddings)

    def shift(task: PreEmbeddedTask) -> PreEmbeddedTask:
        return PreEmbeddedTask(
            task_id=task.task_id,
            source=task.source,
            kind=task.kind,
            phrase=task.phrase,
            family_id=task.family_id,
            descriptions=task.descriptions,
            pos_indices=task.pos_indices + offset,
            hard_neg_indices=task.hard_neg_indices + offset,
            oracle_w=task.oracle_w,
            oracle_b=task.oracle_b,
        )

    return MultiTaskBundle(
        embed_model=a.embed_model,
        text_prefix=a.text_prefix,
        embeddings=np.vstack([a.embeddings, b.embeddings]),
        train_tasks=a.train_tasks + [shift(t) for t in b.train_tasks],
        val_tasks=a.val_tasks + [shift(t) for t in b.val_tasks],
        train_pool_indices=np.concatenate([a.train_pool_indices, b.train_pool_indices + offset]),
        val_pool_indices=np.concatenate([a.val_pool_indices, b.val_pool_indices + offset]),
    )


if __name__ == "__main__":
    import argparse
    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    from benchmark_separability import get_prefixes

    parser = argparse.ArgumentParser(description="Build and cache pre-embedded multi-task bundle (CPU-only).")
    parser.add_argument("--embed-model", default="intfloat/e5-base-v2")
    parser.add_argument("--max-per-class", type=int, default=50)
    args = parser.parse_args()

    t_pref, _ = get_prefixes(args.embed_model)
    bundle = load_or_build_multitask_bundle(
        embed_model=args.embed_model,
        text_prefix=t_pref,
        max_per_class=args.max_per_class,
        device="cpu",
    )
    print(
        f"Ready: {len(bundle.train_tasks)} train tasks, {len(bundle.val_tasks)} unseen val tasks, "
        f"embeddings={bundle.embeddings.shape}"
    )

