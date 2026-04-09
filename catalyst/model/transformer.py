"""Catalyst Transformer -- Flax linen GPT with constrained decoding support."""
from __future__ import annotations

import math

import flax.linen as nn
import jax
import jax.numpy as jnp
from flax.linen import initializers

from catalyst.config import CatalystConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""
    @nn.compact
    def __call__(self, x):
        # Use learned scale, no bias
        scale = self.param("scale", initializers.ones, (x.shape[-1],))
        rms = jnp.sqrt(jnp.mean(x ** 2, axis=-1, keepdims=True) + 1e-6)
        return x / rms * scale


def precompute_freqs(dim: int, max_len: int, theta: float = 10000.0) -> jnp.ndarray:
    """Precompute RoPE frequencies. Returns [max_len, dim//2, 2]."""
    freqs = 1.0 / (theta ** (jnp.arange(0, dim, 2, dtype=jnp.float32) / dim))
    t = jnp.arange(max_len, dtype=jnp.float32)
    angles = jnp.outer(t, freqs)  # [max_len, dim//2]
    return jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=-1)  # [max_len, dim//2, 2]


def apply_rope(x: jnp.ndarray, freqs: jnp.ndarray) -> jnp.ndarray:
    """Apply RoPE to input. x: [..., seq_len, n_head, head_dim], freqs: [seq_len, head_dim//2, 2]."""
    # Reshape x to [..., seq_len, n_head, head_dim//2, 2]
    *batch, seq_len, n_head, head_dim = x.shape
    x = x.reshape(*batch, seq_len, n_head, head_dim // 2, 2)
    # freqs: [seq_len, head_dim//2, 2] -> broadcast over batch and n_head
    cos = freqs[:seq_len, :, 0]  # [seq_len, head_dim//2]
    sin = freqs[:seq_len, :, 1]
    cos = cos[:, None, :, None]  # [seq_len, 1, head_dim//2, 1] -> broadcast
    sin = sin[:, None, :, None]
    # Complex rotation
    x0 = x[..., 0]
    x1 = x[..., 1]
    out0 = x0 * cos[..., 0] - x1 * sin[..., 0]
    out1 = x0 * sin[..., 0] + x1 * cos[..., 0]
    return jnp.stack([out0, out1], axis=-1).reshape(*batch, seq_len, n_head, head_dim)


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with QK norm and RoPE."""
    config: CatalystConfig

    @nn.compact
    def __call__(self, x, freqs, mask=None):
        B, T, C = x.shape
        cfg = self.config
        head_dim = C // cfg.n_head

        # QKV projection
        qkv = nn.Dense(3 * C, use_bias=False, name="qkv")(x)
        q, k, v = jnp.split(qkv, 3, axis=-1)

        # Reshape to [B, T, n_head, head_dim]
        q = q.reshape(B, T, cfg.n_head, head_dim)
        k = k.reshape(B, T, cfg.n_head, head_dim)
        v = v.reshape(B, T, cfg.n_head, head_dim)

        # QK normalization
        q = RMSNorm(name="q_norm")(q)
        k = RMSNorm(name="k_norm")(k)

        # RoPE
        q = apply_rope(q, freqs)
        k = apply_rope(k, freqs)

        # Attention: [B, n_head, T, head_dim]
        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        scale = 1.0 / math.sqrt(head_dim)
        attn = jnp.matmul(q, k.transpose(0, 1, 3, 2)) * scale

        # Causal mask
        causal = jnp.tril(jnp.ones((T, T), dtype=jnp.bool_))
        attn = jnp.where(causal[None, None, :, :], attn, -1e9)

        if mask is not None:
            # mask: [B, T] -> [B, 1, 1, T]
            attn = jnp.where(mask[:, None, None, :], attn, -1e9)

        attn = jax.nn.softmax(attn, axis=-1)
        out = jnp.matmul(attn, v)  # [B, n_head, T, head_dim]
        out = out.transpose(0, 2, 1, 3).reshape(B, T, C)

        # Output projection
        out_init = initializers.normal(stddev=0.02 / math.sqrt(2 * self.config.n_layer))
        return nn.Dense(C, use_bias=False, name="out_proj", kernel_init=out_init)(out)


class SwiGLUMLP(nn.Module):
    """SwiGLU MLP: effective expansion = mlp_dim (gate + up are each mlp_dim)."""
    config: CatalystConfig

    @nn.compact
    def __call__(self, x):
        cfg = self.config
        gate = nn.Dense(cfg.mlp_dim, use_bias=False, name="gate")(x)
        up = nn.Dense(cfg.mlp_dim, use_bias=False, name="up")(x)
        x = jax.nn.silu(gate) * up
        down_init = initializers.normal(stddev=0.02 / math.sqrt(2 * cfg.n_layer))
        return nn.Dense(cfg.n_embd, use_bias=False, name="down", kernel_init=down_init)(x)


class ReLUSquaredMLP(nn.Module):
    """ReLU² MLP (nanochat). Hidden dim = 3 * n_embd to match SwiGLU param count."""
    config: CatalystConfig

    @nn.compact
    def __call__(self, x):
        cfg = self.config
        # SwiGLU has 3 matrices of (n_embd, mlp_dim) = 3 * n_embd * 2*n_embd = 6*n_embd²
        # ReLU² has 2 matrices: match with hidden = 3 * n_embd → 2 * n_embd * 3*n_embd = 6*n_embd²
        hidden_dim = cfg.n_embd * 3
        x = nn.Dense(hidden_dim, use_bias=False, name="up")(x)
        x = jnp.minimum(jax.nn.relu(x), 30.0) ** 2
        down_init = initializers.normal(stddev=0.02 / math.sqrt(2 * cfg.n_layer))
        return nn.Dense(cfg.n_embd, use_bias=False, name="down", kernel_init=down_init)(x)


class TransformerBlock(nn.Module):
    """Pre-norm transformer block with attention + MLP (SwiGLU or ReLU²)."""
    config: CatalystConfig

    @nn.compact
    def __call__(self, x, freqs, mask=None):
        x = x + CausalSelfAttention(self.config, name="attn")(
            RMSNorm(name="ln1")(x), freqs, mask
        )
        if self.config.mlp_type == "relu2":
            mlp = ReLUSquaredMLP(self.config, name="mlp")
        elif self.config.mlp_type == "swiglu":
            mlp = SwiGLUMLP(self.config, name="mlp")
        else:
            raise ValueError(f"Unknown mlp_type: {self.config.mlp_type!r}")
        x = x + mlp(RMSNorm(name="ln2")(x))
        return x


class CatalystTransformer(nn.Module):
    """Full transformer model with weight tying."""
    config: CatalystConfig

    @nn.compact
    def __call__(self, input_ids, mask=None, train=True):
        """Forward pass. input_ids: [B, T] int32, returns logits [B, T, V]."""
        cfg = self.config
        B, T = input_ids.shape

        # Token embedding
        embed = nn.Embed(
            cfg.vocab_size, cfg.n_embd, name="embed",
            embedding_init=initializers.normal(stddev=1.0 / math.sqrt(cfg.n_embd)),
        )
        x = embed(input_ids)

        # Precompute RoPE frequencies
        head_dim = cfg.n_embd // cfg.n_head
        freqs = precompute_freqs(head_dim, cfg.max_seq_len)

        # Per-layer residual scalars: x0 is the normalized initial embedding
        if cfg.use_residual_scalars:
            x0 = RMSNorm(name="ln_x0")(x)

        # Transformer blocks
        for i in range(cfg.n_layer):
            block_out = TransformerBlock(cfg, name=f"block_{i}")(x, freqs, mask)
            if cfg.use_residual_scalars:
                resid_lambda = self.param(
                    f"resid_lambda_{i}", lambda _, s: jnp.full(s, 0.9), (1,),
                )
                x0_lambda = self.param(
                    f"x0_lambda_{i}",
                    lambda _, s: jnp.full(s, 0.1),
                    (1,),
                )
                # Extract sublayer outputs (block_out = x + attn + mlp)
                sublayer = block_out - x
                x = resid_lambda * x + sublayer + x0_lambda * x0
            else:
                x = block_out

        x = RMSNorm(name="ln_f")(x)

        # Weight-tied lm_head: reuse embedding weights
        logits = embed.attend(x)  # [B, T, vocab_size]

        # Logit softcapping: bounds logits to [-cap, cap]
        if cfg.logit_cap > 0:
            cap = cfg.logit_cap
            logits = cap * jnp.tanh(logits.astype(jnp.float32) / cap)

        return logits

    def decode_step(self, token, kv_cache, pos, config=None):
        """Single autoregressive decode step with KV cache.

        This is a simplified version for inference. For full KV cache,
        we need to structure this differently.

        Args:
            token: [B, 1] int32
            kv_cache: list of (k, v) pairs, each [B, n_head, cache_len, head_dim]
            pos: current position index (int)
            config: CatalystConfig (uses self.config if None)

        Returns:
            logits: [B, vocab_size]
            new_kv_cache
        """
        # This method is implemented as a standalone function below
        # because Flax modules work differently for cached inference
        raise NotImplementedError("Use generate_step() function instead")


def compute_loss(params, batch, config, model):
    """Compute cross-entropy loss masked by loss_mask.

    Args:
        params: model parameters
        batch: dict with 'input_ids' [B, T] and 'loss_mask' [B, T]
        config: CatalystConfig
        model: CatalystTransformer instance

    Returns:
        scalar loss
    """
    input_ids = batch["input_ids"]
    loss_mask = batch["loss_mask"]

    # Shift: predict next token
    logits = model.apply(params, input_ids[:, :-1], train=True)
    targets = input_ids[:, 1:]
    mask = loss_mask[:, 1:]

    # Cross-entropy
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    target_log_probs = jnp.take_along_axis(
        log_probs, targets[:, :, None], axis=-1
    ).squeeze(-1)

    # Masked mean
    loss = -jnp.sum(target_log_probs * mask) / jnp.maximum(jnp.sum(mask), 1.0)
    return loss


# ---------------------------------------------------------------------------
# KV-cache inference helpers
# ---------------------------------------------------------------------------

def init_kv_cache(config: CatalystConfig, batch_size: int = 1):
    """Initialize empty KV cache for all layers.

    Returns list of (k, v) pairs, each [B, n_head, 0, head_dim].
    """
    head_dim = config.n_embd // config.n_head
    cache = []
    for _ in range(config.n_layer):
        k = jnp.zeros((batch_size, config.n_head, 0, head_dim))
        v = jnp.zeros((batch_size, config.n_head, 0, head_dim))
        cache.append((k, v))
    return cache


def generate_step(params, model, token_ids, kv_cache, pos, config):
    """Single autoregressive step using the full model for simplicity.

    For production, this should use proper KV caching in the attention layers.
    Here we use a simpler approach: run full forward pass on accumulated tokens.

    Args:
        params: model parameters
        model: CatalystTransformer
        token_ids: [B, pos+1] all tokens so far
        kv_cache: unused (for interface compatibility)
        pos: current position
        config: CatalystConfig

    Returns:
        logits: [B, vocab_size] (logits for next token)
        kv_cache: pass-through
    """
    logits = model.apply(params, token_ids, train=False)
    return logits[:, -1, :], kv_cache
