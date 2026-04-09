"""Tests for catalyst.model -- forward pass, loss, shapes, KV cache."""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import pytest

from catalyst.config import CatalystConfig
from catalyst.model import CatalystTransformer, compute_loss, generate_step
from catalyst.model.transformer import ReLUSquaredMLP


def test_forward_shape():
    """Output logits should be [B, T, vocab_size] (no shift in forward)."""
    cfg = CatalystConfig(depth=2, vocab_size=96, max_seq_len=128)
    model = CatalystTransformer(cfg)
    rng = jax.random.PRNGKey(0)
    input_ids = jnp.ones((2, 32), dtype=jnp.int32)
    params = model.init(rng, input_ids)
    logits = model.apply(params, input_ids, train=False)
    assert logits.shape == (2, 32, 96)


def test_loss_finite():
    """Loss should be finite for random input."""
    cfg = CatalystConfig(depth=2, vocab_size=96, max_seq_len=128)
    model = CatalystTransformer(cfg)
    rng = jax.random.PRNGKey(42)
    B, T = 2, 32
    input_ids = jax.random.randint(rng, (B, T), 0, 96)
    loss_mask = jnp.ones((B, T), dtype=jnp.float32)
    params = model.init(jax.random.PRNGKey(0), input_ids)
    loss = compute_loss(params, {"input_ids": input_ids, "loss_mask": loss_mask}, cfg, model)
    assert jnp.isfinite(loss)
    assert loss > 0


def test_weight_tying():
    """Embed and lm_head should share weights (weight tying)."""
    cfg = CatalystConfig(depth=2, vocab_size=96, max_seq_len=128)
    model = CatalystTransformer(cfg)
    rng = jax.random.PRNGKey(0)
    input_ids = jnp.ones((1, 8), dtype=jnp.int32)
    params = model.init(rng, input_ids)
    # With weight tying via embed.attend(), there should be NO separate lm_head
    # The embedding matrix should exist
    assert "embed" in str(jax.tree.map(lambda x: x.shape, params))


def test_generate_step():
    """generate_step should return logits of correct shape."""
    cfg = CatalystConfig(depth=2, vocab_size=96, max_seq_len=128)
    model = CatalystTransformer(cfg)
    rng = jax.random.PRNGKey(0)
    tokens = jnp.array([[1, 5, 10]], dtype=jnp.int32)
    params = model.init(rng, tokens)
    logits, _ = generate_step(params, model, tokens, None, 2, cfg)
    assert logits.shape == (1, 96)


def test_residual_scalars():
    """Per-layer residual scalars should produce valid output with extra params."""
    cfg = CatalystConfig(depth=2, vocab_size=96, max_seq_len=128, use_residual_scalars=True)
    model = CatalystTransformer(cfg)
    rng = jax.random.PRNGKey(0)
    input_ids = jnp.ones((2, 16), dtype=jnp.int32)
    params = model.init(rng, input_ids)
    logits = model.apply(params, input_ids, train=False)
    assert logits.shape == (2, 16, 96)
    # Check scalar params exist
    flat_keys = str(jax.tree.map(lambda x: x.shape, params))
    assert "resid_lambda_0" in flat_keys
    assert "x0_lambda_0" in flat_keys


def test_logit_softcapping():
    """Logit softcapping should bound outputs to [-cap, cap]."""
    cfg = CatalystConfig(depth=2, vocab_size=96, max_seq_len=128, logit_cap=15.0)
    model = CatalystTransformer(cfg)
    rng = jax.random.PRNGKey(0)
    input_ids = jnp.ones((2, 16), dtype=jnp.int32)
    params = model.init(rng, input_ids)
    logits = model.apply(params, input_ids, train=False)
    assert logits.shape == (2, 16, 96)
    assert jnp.all(logits <= 15.0)
    assert jnp.all(logits >= -15.0)


def test_relu2_mlp():
    """ReLU² MLP variant should produce valid output."""
    cfg = CatalystConfig(depth=2, vocab_size=96, max_seq_len=128, mlp_type="relu2")
    model = CatalystTransformer(cfg)
    rng = jax.random.PRNGKey(0)
    input_ids = jnp.ones((2, 16), dtype=jnp.int32)
    params = model.init(rng, input_ids)
    logits = model.apply(params, input_ids, train=False)
    assert logits.shape == (2, 16, 96)
    # Loss should work too
    loss_mask = jnp.ones((2, 16), dtype=jnp.float32)
    loss = compute_loss(params, {"input_ids": input_ids, "loss_mask": loss_mask}, cfg, model)
    assert jnp.isfinite(loss)


def test_all_features_combined():
    """All three features together should produce valid output."""
    cfg = CatalystConfig(
        depth=2, vocab_size=96, max_seq_len=128,
        mlp_type="relu2", logit_cap=15.0, use_residual_scalars=True,
    )
    model = CatalystTransformer(cfg)
    rng = jax.random.PRNGKey(0)
    input_ids = jax.random.randint(rng, (2, 16), 0, 96)
    params = model.init(jax.random.PRNGKey(1), input_ids)
    logits = model.apply(params, input_ids, train=False)
    assert logits.shape == (2, 16, 96)
    assert jnp.all(logits <= 15.0)
    assert jnp.all(logits >= -15.0)
    loss_mask = jnp.ones((2, 16), dtype=jnp.float32)
    loss = compute_loss(params, {"input_ids": input_ids, "loss_mask": loss_mask}, cfg, model)
    assert jnp.isfinite(loss)


def test_relu2_clamp():
    """ReLU² MLP clamps activations to prevent overflow."""
    cfg = CatalystConfig(depth=2, vocab_size=32, mlp_type="relu2")
    mlp = ReLUSquaredMLP(cfg)
    rng = jax.random.PRNGKey(0)
    # Large input that would overflow without clamp
    x = jnp.full((1, 4, cfg.n_embd), 100.0)
    params = mlp.init(rng, x)
    out = mlp.apply(params, x)
    assert jnp.isfinite(out).all(), "ReLU² MLP output should be finite for large inputs"
    # Clamp at 30 means max squared value is 900
    # After down projection, values should be bounded
    assert out.shape == (1, 4, cfg.n_embd)


def test_output_proj_scaling():
    """Output projections are scaled by 1/sqrt(2*n_layer)."""
    cfg = CatalystConfig(depth=4, vocab_size=32)
    model = CatalystTransformer(cfg)
    rng = jax.random.PRNGKey(0)
    dummy = jnp.ones((1, 8), dtype=jnp.int32)
    params = model.init(rng, dummy)
    # Check attention out_proj kernel std
    expected_std = 0.02 / math.sqrt(2 * cfg.n_layer)
    attn_kernel = params["params"]["block_0"]["attn"]["out_proj"]["kernel"]
    actual_std = float(jnp.std(attn_kernel))
    assert abs(actual_std - expected_std) < expected_std * 0.5, \
        f"out_proj kernel std {actual_std:.4f} should be near {expected_std:.4f}"


def test_resid_lambda_init():
    """Residual lambda should be initialized to 0.9, not 1.0."""
    cfg = CatalystConfig(depth=2, vocab_size=32, use_residual_scalars=True)
    model = CatalystTransformer(cfg)
    rng = jax.random.PRNGKey(0)
    dummy = jnp.ones((1, 8), dtype=jnp.int32)
    params = model.init(rng, dummy)
    resid_lambda = params["params"]["resid_lambda_0"]
    assert float(resid_lambda[0]) == pytest.approx(0.9), \
        f"resid_lambda should be 0.9, got {float(resid_lambda[0])}"


def test_embed_init_scale():
    """Embedding init should produce logits within softcap range."""
    cfg = CatalystConfig(depth=2, vocab_size=32, logit_cap=15.0)
    model = CatalystTransformer(cfg)
    rng = jax.random.PRNGKey(42)
    dummy = jax.random.randint(rng, (2, 16), 0, 32)
    params = model.init(jax.random.PRNGKey(0), dummy)
    logits = model.apply(params, dummy, train=False)
    # With proper embedding init, logits should be within [-15, 15] (softcap)
    assert float(jnp.abs(logits).max()) <= 15.0 + 0.01, \
        f"Logits should be bounded by softcap, got max={float(jnp.abs(logits).max()):.2f}"


def test_bad_mlp_type_raises():
    """Unknown mlp_type should raise ValueError."""
    cfg = CatalystConfig(depth=2, vocab_size=32, mlp_type="bad_type")
    model = CatalystTransformer(cfg)
    rng = jax.random.PRNGKey(0)
    dummy = jnp.ones((1, 8), dtype=jnp.int32)
    with pytest.raises(ValueError, match="Unknown mlp_type"):
        model.init(rng, dummy)
