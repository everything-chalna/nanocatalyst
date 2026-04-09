"""Depth-scaling configuration for Catalyst Transformer."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class CatalystConfig:
    """Single-parameter depth-scaling config (nanochat style).

    depth controls all model dimensions:
      n_embd  = depth × 64
      n_head  = n_embd / 64  (head_dim=64 fixed)
      n_layer = depth
      mlp_dim = n_embd × 2   (SwiGLU: effective 4x)
    """
    depth: int = 8
    vocab_size: int = 96
    max_seq_len: int = 4096

    # Derived (computed in __post_init__)
    n_embd: int = field(init=False)
    n_head: int = field(init=False)
    n_layer: int = field(init=False)
    mlp_dim: int = field(init=False)

    # Architecture options (nanochat-inspired, all ON by default)
    mlp_type: str = "relu2"            # "swiglu" or "relu2"
    logit_cap: float = 15.0            # 0 = disabled, 15.0 = nanochat default
    use_residual_scalars: bool = True   # per-layer λ_resid * x + λ_x0 * x0

    # Training hyperparams
    learning_rate: float = 1e-3
    warmup_frac: float = 0.02
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    num_epochs: int = 20

    def __post_init__(self):
        self.n_embd = self.depth * 64
        self.n_head = self.n_embd // 64
        self.n_layer = self.depth
        self.mlp_dim = self.n_embd * 2

    @property
    def per_device_batch(self) -> int:
        """Smaller models get larger batches."""
        if self.depth <= 6:
            return 16
        if self.depth <= 8:
            return 8
        return 4

    @property
    def approx_params(self) -> int:
        """Approximate parameter count: 12 * n_layer * n_embd^2."""
        return 12 * self.n_layer * self.n_embd ** 2

    @property
    def chinchilla_tokens(self) -> int:
        """Chinchilla-optimal token count (~10.5x params)."""
        return int(self.approx_params * 10.5)

    def to_dict(self) -> dict:
        """Serialize to dict (only init fields)."""
        return {
            "depth": self.depth,
            "vocab_size": self.vocab_size,
            "max_seq_len": self.max_seq_len,
            "mlp_type": self.mlp_type,
            "logit_cap": self.logit_cap,
            "use_residual_scalars": self.use_residual_scalars,
            "learning_rate": self.learning_rate,
            "warmup_frac": self.warmup_frac,
            "weight_decay": self.weight_decay,
            "grad_clip": self.grad_clip,
            "num_epochs": self.num_epochs,
        }

    @classmethod
    def from_dict(cls, d: dict) -> CatalystConfig:
        """Reconstruct from dict."""
        return cls(**{k: v for k, v in d.items() if k in {
            "depth", "vocab_size", "max_seq_len",
            "mlp_type", "logit_cap", "use_residual_scalars",
            "learning_rate", "warmup_frac", "weight_decay",
            "grad_clip", "num_epochs",
        }})

    def save(self, path: Path | str) -> None:
        """Save config as JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: Path | str) -> CatalystConfig:
        """Load config from JSON."""
        return cls.from_dict(json.loads(Path(path).read_text()))
