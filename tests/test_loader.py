"""Tests for catalyst.loader — batching and sharding."""
from __future__ import annotations

import numpy as np
import pytest

from catalyst.loader import make_batches, shard_batch


def test_make_batches_shape():
    """Batches have correct shape and count."""
    rng = np.random.default_rng(42)
    data = {
        "input_ids": rng.integers(0, 96, size=(100, 64), dtype=np.int32),
        "loss_mask": np.ones((100, 64), dtype=np.int32),
    }
    batches = list(make_batches(data, batch_size=16, rng=rng))
    assert len(batches) == 6  # 100 // 16 = 6 (remainder dropped)
    assert batches[0]["input_ids"].shape == (16, 64)
    assert batches[0]["loss_mask"].shape == (16, 64)


def test_make_batches_shuffle():
    """Shuffling produces different order."""
    data = {
        "input_ids": np.arange(32).reshape(32, 1).astype(np.int32),
        "loss_mask": np.ones((32, 1), dtype=np.int32),
    }
    rng1 = np.random.default_rng(0)
    rng2 = np.random.default_rng(1)
    b1 = list(make_batches(data, batch_size=8, rng=rng1, shuffle=True))
    b2 = list(make_batches(data, batch_size=8, rng=rng2, shuffle=True))
    # Different seeds should give different orders
    all_same = all(np.array_equal(a["input_ids"], b["input_ids"]) for a, b in zip(b1, b2))
    assert not all_same


def test_shard_batch():
    """Shard splits batch across devices."""
    batch = {
        "input_ids": np.ones((8, 64), dtype=np.int32),
        "loss_mask": np.ones((8, 64), dtype=np.int32),
    }
    sharded = shard_batch(batch, n_devices=4)
    assert sharded["input_ids"].shape == (4, 2, 64)
    assert sharded["loss_mask"].shape == (4, 2, 64)
