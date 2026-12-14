"""Fast offline smoke tests for instant-svm core components (CPU-only, no network)."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

from instant_svm.datasets_builder import load_or_build_synthetic_bundle, merge_bundles
from instant_svm.model import GeneratedSVM, compute_hypernet_loss


class _FakeEmbedder:
    """Deterministic lightweight embedder for fast offline testing."""

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self.dim = 32

    def encode(self, texts: list[str], normalize_embeddings: bool = True, **kwargs) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, txt in enumerate(texts):
            seed = abs(hash(txt)) % (2**32)
            vec = np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32)
            # Inject a slight class signal for positive-looking synthetic test texts
            if "MATCH_SIGNAL" in txt:
                vec[0] += 3.0
            if normalize_embeddings:
                vec /= np.linalg.norm(vec) + 1e-12
            out[i] = vec
        return out


def test_generated_svm_roundtrip() -> None:
    w = np.array([1.0, -2.0, 0.5], dtype=np.float32)
    svm = GeneratedSVM(w=w, b=0.25, description="test task", embed_model="fake")
    x = np.array([[2.0, 0.0, 0.0], [-2.0, 1.0, 0.0]], dtype=np.float32)
    scores = svm.score(x)
    assert np.allclose(scores, [2.25, -3.75])
    assert svm.predict(x).tolist() == [1, -1]

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "svm.json"
        svm.save(path)
        loaded = GeneratedSVM.load(path)
        assert np.allclose(loaded.w, svm.w)
        assert loaded.b == svm.b
        assert loaded.description == svm.description


def test_hypernet_loss_modes() -> None:
    B, N, D = 4, 12, 16
    w = torch.randn(B, D, requires_grad=True)
    b = torch.zeros(B, requires_grad=True)
    delta_w = torch.randn(B, D, requires_grad=True)
    x = torch.nn.functional.normalize(torch.randn(B, N, D), dim=-1)
    y = torch.cat([torch.ones(B, N // 2), torch.zeros(B, N // 2)], dim=1)
    oracle_w = torch.randn(B, D)

    for mode in ("bce", "hinge", "hybrid"):
        loss, metrics = compute_hypernet_loss(
            w=w,
            b=b,
            x=x,
            y=y,
            loss_type=mode,
            delta_w=delta_w,
            delta_reg_weight=0.05,
            oracle_w=oracle_w,
            distill_weight=0.1,
        )
        assert torch.isfinite(loss)
        loss.backward()
        assert w.grad is not None and torch.isfinite(w.grad).all()
        assert 0.0 <= metrics["acc"] <= 1.0
        w.grad = None
        b.grad = None
        delta_w.grad = None


def test_synthetic_jsonl_loader_and_merge() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        jsonl_path = tmp_path / "synth.jsonl"
        rows = []
        for idx in range(6):
            rows.append({
                "domain": "testing",
                "idea": f"detect synthetic concept {idx}",
                "descriptions": [f"Detect concept {idx}", f"Is this concept {idx}?"],
                "positives": [f"MATCH_SIGNAL positive example {idx}-{j}" for j in range(8)],
                "hard_negatives": [f"hard negative example {idx}-{j}" for j in range(8)],
            })
        jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        with patch("instant_svm.datasets_builder.SentenceTransformer", _FakeEmbedder):
            b1 = load_or_build_synthetic_bundle(
                jsonl_path=jsonl_path,
                embed_model="fake/model",
                cache_dir=tmp_path / "cache",
                val_fraction=0.2,
            )
            # Second call should hit cache cleanly
            b2 = load_or_build_synthetic_bundle(
                jsonl_path=jsonl_path,
                embed_model="fake/model",
                cache_dir=tmp_path / "cache",
                val_fraction=0.2,
            )

        assert len(b1.train_tasks) == 5
        assert len(b1.val_tasks) == 1
        assert b1.embeddings.shape == b2.embeddings.shape

        for original, cached in zip(b1.train_tasks + b1.val_tasks, b2.train_tasks + b2.val_tasks, strict=True):
            np.testing.assert_array_equal(original.pos_indices, cached.pos_indices)
            np.testing.assert_array_equal(original.hard_neg_indices, cached.hard_neg_indices)
            np.testing.assert_array_equal(original.oracle_w, cached.oracle_w)

        merged = merge_bundles(b1, b2)
        assert len(merged.train_tasks) == 10
        assert len(merged.val_tasks) == 2
        assert merged.embeddings.shape[0] == b1.embeddings.shape[0] * 2
        # Verify shifted indices are in bounds
        for t in merged.train_tasks + merged.val_tasks:
            assert int(t.pos_indices.max()) < len(merged.embeddings)
            assert int(t.hard_neg_indices.max()) < len(merged.embeddings)


if __name__ == "__main__":
    test_generated_svm_roundtrip()
    test_hypernet_loss_modes()
    test_synthetic_jsonl_loader_and_merge()
    print("All instant-svm pipeline smoke tests PASSED!")
