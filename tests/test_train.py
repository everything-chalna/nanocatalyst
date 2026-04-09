"""Tests for catalyst.train — schedule, train state, train step."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax

from catalyst.config import CatalystConfig
from catalyst.train import wsd_schedule, create_train_state, TrainState


def test_wsd_schedule_shape():
    """WSD schedule should produce correct learning rates at key points."""
    schedule = wsd_schedule(total_steps=1000, lr_max=1e-3, warmup_frac=0.1, decay_frac=0.3)
    # At step 0: should be ~0 (start of warmup)
    lr_0 = schedule(0)
    assert float(lr_0) < 1e-4
    # At step 100 (end of warmup): should be ~lr_max
    lr_100 = schedule(100)
    assert abs(float(lr_100) - 1e-3) < 1e-4
    # At step 500 (middle of stable): should be ~lr_max
    lr_500 = schedule(500)
    assert abs(float(lr_500) - 1e-3) < 1e-4
    # At step 999 (near end): should be near 0
    lr_999 = schedule(999)
    assert float(lr_999) < 5e-4


def test_create_train_state():
    """TrainState should be created with correct param shapes."""
    cfg = CatalystConfig(depth=2, vocab_size=96, max_seq_len=128)
    rng = jax.random.PRNGKey(0)
    state = create_train_state(cfg, rng, total_steps=100)
    assert isinstance(state, TrainState)
    # Should have parameters
    n_params = sum(p.size for p in jax.tree.leaves(state.params))
    assert n_params > 0
    print(f"  depth=2 param count: {n_params:,}")


def test_train_step_reduces_loss():
    """A few train steps should reduce loss (sanity check)."""
    cfg = CatalystConfig(depth=2, vocab_size=96, max_seq_len=64)
    rng = jax.random.PRNGKey(0)
    state = create_train_state(cfg, rng, total_steps=100)

    # Create a simple batch
    B, T = 4, 32
    key = jax.random.PRNGKey(1)
    input_ids = jax.random.randint(key, (B, T), 0, 96)
    loss_mask = jnp.ones((B, T), dtype=jnp.float32)
    batch = {"input_ids": input_ids, "loss_mask": loss_mask}

    from catalyst.model import CatalystTransformer, compute_loss

    model = CatalystTransformer(cfg)

    def loss_fn(params):
        return compute_loss(params, batch, cfg, model)

    # Compute initial loss
    loss_0 = float(loss_fn(state.params))

    # Run a few gradient steps manually
    for _ in range(5):
        loss, grads = jax.value_and_grad(loss_fn)(state.params)
        state = state.apply_gradients(grads=grads)

    loss_5 = float(loss_fn(state.params))
    assert loss_5 < loss_0, f"Loss should decrease: {loss_0:.4f} → {loss_5:.4f}"
