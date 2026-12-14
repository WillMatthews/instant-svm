"""Hypernetwork that maps a text task description to linear SVM weights (w, b)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


@dataclass
class GeneratedSVM:
    """Standalone classifier: score(x) = w @ x + b, or for k hyperplanes (w: (k, d), b: (k,))
    a soft OR, score(x) = logsumexp_k(w_k @ x + b_k)."""

    w: np.ndarray  # shape: (d,) or (k, d)
    b: float | np.ndarray
    description: str
    embed_model: str = ""

    def score(self, x: np.ndarray) -> np.ndarray:
        """Return signed margin scores for embedding(s) x of shape (..., d)."""
        x = np.asarray(x, dtype=np.float32)
        if self.w.ndim == 1:
            return x @ self.w + self.b
        s = x @ self.w.T + np.asarray(self.b, dtype=np.float32)
        m = s.max(axis=-1, keepdims=True)
        return (m + np.log(np.exp(s - m).sum(axis=-1, keepdims=True)))[..., 0]

    def predict(self, x: np.ndarray, threshold: float = 0.0) -> np.ndarray:
        """Return +1 / -1 predictions."""
        scores = self.score(x)
        return np.where(scores >= threshold, 1, -1)

    def complement(self) -> "GeneratedSVM":
        """Reverse a single rule's margin. Exact ties still predict positive."""
        if self.w.ndim != 1:
            raise ValueError("A soft OR cannot be complemented by negating its planes")
        return GeneratedSVM(-self.w, -self.b, f"NOT ({self.description})", self.embed_model)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "description": self.description,
            "embed_model": self.embed_model,
            "b": np.asarray(self.b, dtype=np.float32).tolist(),
            "w": self.w.astype(np.float32).tolist(),
        }
        path.write_text(json.dumps(payload, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "GeneratedSVM":
        payload = json.loads(Path(path).read_text())
        return cls(
            w=np.array(payload["w"], dtype=np.float32),
            b=payload["b"] if isinstance(payload["b"], list) else float(payload["b"]),
            description=payload["description"],
            embed_model=payload.get("embed_model", ""),
        )


def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1e-6)
    return summed / denom


class InstantSVMHypernet(nn.Module):
    """Maps a natural-language task description to linear SVM parameters (w, b).

    Architecture:
      description -> pretrained transformer encoder -> pooled representation h
                  -> MLP head -> (w in R^d, b in R)

    When `use_residual_w=True` and encoder hidden dim == target_dim, initializes
    with a learnable scaled skip connection from normalized h into w so the model
    starts near semantic direction alignment and learns the true max-margin shift.
    """

    def __init__(
        self,
        backbone_name: str,
        target_dim: int,
        hidden_mult: int = 2,
        dropout: float = 0.1,
        pooling: str = "mean",
        trainable_layers: int | None = None,
        use_residual_w: bool = True,
        init_w_scale: float = 6.0,
        prior_name: str | None = None,
        grad_checkpointing: bool = False,
        n_planes: int = 1,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.target_dim = target_dim
        self.pooling = pooling
        self.n_planes = n_planes

        self.tokenizer = AutoTokenizer.from_pretrained(backbone_name)
        try:
            self.encoder = AutoModel.from_pretrained(backbone_name, use_kernels=False)
        except TypeError:
            self.encoder = AutoModel.from_pretrained(backbone_name)
        hidden_size = int(self.encoder.config.hidden_size)
        if grad_checkpointing:
            self.encoder.gradient_checkpointing_enable()

        # Optional frozen "prior" encoder living in the target embedding space (e.g. e5-base when the
        # trainable prompt encoder is e5-large): it supplies the residual direction, so a larger or
        # different prompt encoder keeps the semantic prior that the residual skip relies on.
        self.prior_name = prior_name
        self.prior_encoder = None
        if prior_name:
            self.prior_tokenizer = AutoTokenizer.from_pretrained(prior_name)
            self.prior_encoder = AutoModel.from_pretrained(prior_name)
            for p_ in self.prior_encoder.parameters():
                p_.requires_grad = False
            prior_dim = int(self.prior_encoder.config.hidden_size)
            if prior_dim != target_dim:
                raise ValueError(f"prior encoder dim {prior_dim} != target_dim {target_dim}")

        if trainable_layers is not None:
            self._freeze_bottom_layers(trainable_layers)

        mlp_dim = max(128, hidden_size // 2) if hidden_mult <= 0 else hidden_size * hidden_mult
        self.head_norm = nn.LayerNorm(hidden_size)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, n_planes * (target_dim + 1)),
        )
        # Zero-init final layer so when use_residual_w=True, step 0 starts cleanly
        # at the exact pretrained semantic direction with zero random noise.
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        if n_planes > 1:
            # Extra hyperplanes start slightly perturbed (to break the symmetry of the soft OR) and
            # switched off (low bias), so step 0 behaves like the single-plane model.
            with torch.no_grad():
                wv = self.head[-1].weight.view(n_planes, target_dim + 1, -1)
                bv = self.head[-1].bias.view(n_planes, target_dim + 1)
                wv[1:, :target_dim].normal_(0.0, 1e-3)
                bv[1:, target_dim] = -4.0

        self.use_residual_w = use_residual_w and (hidden_size == target_dim or self.prior_encoder is not None)
        if self.use_residual_w:
            self.residual_scale = nn.Parameter(torch.tensor(init_w_scale, dtype=torch.float32))
            self.residual_bias = nn.Parameter(torch.tensor(-init_w_scale * 0.78, dtype=torch.float32))

        # Optional frozen background embedding mean for analytical cone-centering:
        #   w @ (x - bg_mean) + b_centered == w @ x + (b_centered - w @ bg_mean)
        # Eliminates cone-projection drift on unseen prompts with zero runtime overhead.
        self.register_buffer("bg_mean", torch.zeros(target_dim, dtype=torch.float32))
        self.use_cone_centering = False

    def set_bg_mean(self, bg_mean: np.ndarray | torch.Tensor) -> None:
        """Enable analytical cone-centering using the frozen embedder's background mean vector."""
        vec = torch.as_tensor(bg_mean, dtype=torch.float32, device=self.bg_mean.device)
        if vec.shape != (self.target_dim,):
            raise ValueError(f"Expected bg_mean shape ({self.target_dim},), got {tuple(vec.shape)}")
        self.bg_mean.copy_(vec)
        self.use_cone_centering = True
        if self.use_residual_w:
            # With cone-centering enabled, w @ (x - bg_mean) is already centered near 0!
            with torch.no_grad():
                self.residual_bias.fill_(-0.5)

    def _freeze_bottom_layers(self, trainable_layers: int) -> None:
        """Freeze embeddings and all encoder blocks except the top `trainable_layers`."""
        for p in self.encoder.parameters():
            p.requires_grad = False

        if trainable_layers <= 0:
            return

        # Support BERT/RoBERTa/MPNet (`encoder.layer`), ModernBERT (`layers`), DeBERTa (`encoder.layer`).
        layers = None
        if hasattr(self.encoder, "encoder") and hasattr(self.encoder.encoder, "layer"):
            layers = self.encoder.encoder.layer
        elif hasattr(self.encoder, "layers"):
            layers = self.encoder.layers
        elif hasattr(self.encoder, "transformer") and hasattr(self.encoder.transformer, "layer"):
            layers = self.encoder.transformer.layer

        if layers is not None:
            for layer in layers[-trainable_layers:]:
                for p in layer.parameters():
                    p.requires_grad = True

        # Always unfreeze final norm / pooler if present.
        for attr in ("final_norm", "norm", "pooler"):
            mod = getattr(self.encoder, attr, None)
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad = True

    def tokenize(self, descriptions: list[str], device, max_length: int = 96) -> dict:
        toks = self.tokenizer(descriptions, padding=True, truncation=True, max_length=max_length,
                              return_tensors="pt").to(device)
        out = {"input_ids": toks["input_ids"], "attention_mask": toks["attention_mask"]}
        if self.prior_encoder is not None:
            pt = self.prior_tokenizer(descriptions, padding=True, truncation=True, max_length=max_length,
                                      return_tensors="pt").to(device)
            out["prior_input_ids"], out["prior_attention_mask"] = pt["input_ids"], pt["attention_mask"]
        return out

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        prior_input_ids: torch.Tensor | None = None,
        prior_attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        if self.pooling == "cls":
            h = out.last_hidden_state[:, 0]
        else:
            h = _mean_pool(out.last_hidden_state, attention_mask)

        raw = self.head(self.head_norm(h))
        if self.n_planes > 1:
            raw = raw.view(raw.shape[0], self.n_planes, self.target_dim + 1)
        delta_w = raw[..., : self.target_dim]
        delta_b = raw[..., self.target_dim]

        if self.use_residual_w:
            h_res = h
            if self.prior_encoder is not None:
                if prior_input_ids is None:
                    raise ValueError("this hypernet has a prior encoder: call it with tokenize(...) outputs")
                with torch.no_grad():
                    self.prior_encoder.eval()
                    po = self.prior_encoder(input_ids=prior_input_ids, attention_mask=prior_attention_mask)
                    h_res = _mean_pool(po.last_hidden_state, prior_attention_mask).to(h.dtype)
            h_unit = F.normalize(h_res, p=2, dim=-1)
            if self.n_planes > 1:
                h_unit = h_unit.unsqueeze(1)
            w = delta_w + self.residual_scale * h_unit
            b = delta_b + self.residual_bias
        else:
            w = delta_w
            b = delta_b

        if self.use_cone_centering:
            # Analytically cancel the embedding cone offset w @ bg_mean so b stays calibrated on unseen prompts.
            b = b - torch.matmul(w, self.bg_mean.to(w.dtype))  # works per plane for (B, k, d)

        self._last_delta_w = delta_w
        return w, b

    @torch.no_grad()
    def generate_svms(
        self,
        descriptions: list[str],
        embed_model: str = "",
        max_length: int = 128,
        device: torch.device | str | None = None,
    ) -> list[GeneratedSVM]:
        self.eval()
        if device is None:
            device = next(self.parameters()).device
        w, b = self.forward(**self.tokenize(descriptions, device, max_length=max_length))
        w_np = w.detach().cpu().float().numpy()
        b_np = b.detach().cpu().float().numpy()
        return [
            GeneratedSVM(w=w_np[i], b=float(b_np[i]) if b_np.ndim == 1 else b_np[i], description=desc, embed_model=embed_model)
            for i, desc in enumerate(descriptions)
        ]

    @torch.no_grad()
    def generate_svm(
        self,
        description: str,
        embed_model: str = "",
        max_length: int = 128,
        device: torch.device | str | None = None,
    ) -> GeneratedSVM:
        return self.generate_svms([description], embed_model=embed_model, max_length=max_length, device=device)[0]


def batch_logits(w: torch.Tensor, b: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Score one batch once for supervised, consistency and teacher losses."""
    if w.dim() == 3:
        return torch.logsumexp(torch.einsum("bkd,bnd->bkn", w, x) + b.unsqueeze(-1), dim=1)
    return torch.einsum("bd,bnd->bn", w, x) + b.unsqueeze(1)


def compute_hypernet_loss(
    w: torch.Tensor,
    b: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    loss_type: str = "hybrid",
    l2_weight: float = 1e-3,
    delta_w: torch.Tensor | None = None,
    delta_reg_weight: float = 0.0,
    oracle_w: torch.Tensor | None = None,
    distill_weight: float = 0.0,
    logits: torch.Tensor | None = None,
    collect_metrics: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute SVM/BCE function-space loss for a batch of tasks.

    Args:
        w: (B, D) predicted SVM weight vectors
        b: (B,) predicted SVM biases
        x: (B, N, D) precomputed L2-normalized frozen embeddings for N examples per task
        y: (B, N) binary labels in {0.0, 1.0}
        loss_type: "bce", "hinge", or "hybrid" (BCE + squared hinge)
        l2_weight: L2 penalty on ||w||^2 (max-margin regularization)
        oracle_w: optional (B, D) oracle LinearSVC normal vectors for cosine distillation
        distill_weight: weight on auxiliary cosine alignment with oracle_w
    """
    if logits is None:
        logits = batch_logits(w, b, x)

    # Class-balanced per-task sample weights so pos and neg contribute equally
    pos_count = y.sum(dim=1, keepdim=True).clamp(min=1.0)
    neg_count = (1.0 - y).sum(dim=1, keepdim=True).clamp(min=1.0)
    sample_w = torch.where(y > 0.5, 0.5 / pos_count, 0.5 / neg_count)  # sums to 1 per task

    bce_per_ex = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    bce_loss = (bce_per_ex * sample_w).sum(dim=1).mean()

    y_signed = 2.0 * y - 1.0  # {-1, +1}
    hinge_per_ex = F.relu(1.0 - y_signed * logits).pow(2)
    hinge_loss = (hinge_per_ex * sample_w).sum(dim=1).mean()

    if loss_type == "bce":
        cls_loss = bce_loss
    elif loss_type == "hinge":
        cls_loss = hinge_loss
    elif loss_type == "hybrid":
        cls_loss = 0.7 * bce_loss + 0.3 * hinge_loss
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")

    # Max-margin L2 regularization on w + optional trust-region penalty on residual delta_w
    reg_loss = l2_weight * (w.pow(2).sum(dim=-1) / w.shape[-1]).mean()
    if delta_w is not None and delta_reg_weight > 0.0:
        reg_loss = reg_loss + delta_reg_weight * (delta_w.pow(2).sum(dim=-1) / delta_w.shape[-1]).mean()
    total = cls_loss + reg_loss

    distill_val = 0.0
    if oracle_w is not None and distill_weight > 0.0:
        cos_sim = F.cosine_similarity(w if w.dim() == 2 else w[:, 0], oracle_w, dim=-1)
        distill_loss = (1.0 - cos_sim).mean()
        total = total + distill_weight * distill_loss
        if collect_metrics:
            distill_val = float(distill_loss.detach().item())

    # Scalar extraction synchronises CUDA. Training only needs metrics on reporting steps.
    if not collect_metrics:
        return total, {}

    with torch.no_grad():
        preds = (logits >= 0.0).float()
        acc = float((preds == y).float().mean().item())
        w_norm = float(w.norm(dim=-1).mean().item())

    metrics = {
        "loss": float(total.detach().item()),
        "bce": float(bce_loss.detach().item()),
        "hinge": float(hinge_loss.detach().item()),
        "distill": distill_val,
        "acc": acc,
        "w_norm": w_norm,
    }
    return total, metrics
