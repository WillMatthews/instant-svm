"""Post-training checks on compiled planes. These do not select the model."""

import numpy as np


def compressed(data, vectors, ids, mode):
    """Simulate compact weight storage, dequantizing once before float scoring."""
    w = data["weights"]
    if mode == "fp16":
        approx = w.astype(np.float16).astype(np.float32)
    elif mode == "int8":
        scale = np.maximum(abs(w).max(1, keepdims=True) / 127, 1e-20)
        approx = (w / scale).round().astype(np.int8) * scale
    else:
        raise ValueError(mode)
    scores = data["scores"].copy()
    for i in range(0, len(w), 256):
        part = slice(i, i + 256)
        scores[part] += np.einsum(
            "ij,ikj->ik", approx[part] - w[part], vectors[ids[part]]
        )
    return {"scores": scores, "labels": data["labels"]}


def compose(tasks, data):
    """Apply known operators to aligned texts. No labels enter the scoring formula."""
    by_id = {}
    for i, r in enumerate(tasks):
        by_id.setdefault(r["family_id"], {})[r["rule"]] = i
    labels = data["labels"]
    s = data["scores"]
    outputs = {}
    for rules in by_id.values():
        left, right = ("a", "b") if "a" in rules else ("topic", "intent")

        def plane(key, target, rules=rules):
            row = rules[key]
            mapping = dict(
                zip(
                    tasks[row]["texts"], s[row][: len(tasks[row]["texts"])], strict=True
                )
            )
            assert set(mapping) == set(tasks[target]["texts"])
            return np.array([mapping[t] for t in tasks[target]["texts"]])

        for key, i in rules.items():
            if key in (left, right):
                continue
            a = plane(left, i)
            b = plane(right, i)
            logic = {
                "not_" + left: -a,
                "not_" + right: -b,
                "both": np.minimum(a, b),
                "either": np.maximum(a, b),
                left + "_only": np.minimum(a, -b),
                right + "_only": np.minimum(-a, b),
            }
            kind = (
                "inverse"
                if key.startswith("not_")
                else "exclusion"
                if key.endswith("_only")
                else key
            )
            row = np.full(s.shape[1], np.nan)
            row[: len(a)] = logic[key]
            outputs.setdefault(kind, []).append((i, row))
    for kind, items in outputs.items():
        indices = [i for i, _ in items]
        yield (
            kind,
            {"scores": s[indices], "labels": labels[indices]},
            {"scores": np.stack([v for _, v in items]), "labels": labels[indices]},
        )
