"""Tests for catalyst.config — depth scaling and serialization."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from catalyst.config import CatalystConfig


def test_depth_scaling():
    """Verify depth → n_embd/n_head/n_layer/mlp_dim formulas."""
    cfg = CatalystConfig(depth=6)
    assert cfg.n_embd == 384
    assert cfg.n_head == 6
    assert cfg.n_layer == 6
    assert cfg.mlp_dim == 768

    cfg8 = CatalystConfig(depth=8)
    assert cfg8.n_embd == 512
    assert cfg8.n_head == 8
    assert cfg8.n_layer == 8
    assert cfg8.mlp_dim == 1024


def test_approx_params():
    """Check approximate parameter count formula."""
    cfg = CatalystConfig(depth=6)
    expected = 12 * 6 * 384 ** 2
    assert cfg.approx_params == expected


def test_serialization_roundtrip():
    """Config should survive save/load roundtrip."""
    cfg = CatalystConfig(depth=12, learning_rate=5e-4)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "config.json"
        cfg.save(path)
        loaded = CatalystConfig.load(path)
    assert loaded.depth == 12
    assert loaded.learning_rate == 5e-4
    assert loaded.n_embd == 768  # derived recomputed
    assert loaded.n_head == 12


def test_per_device_batch():
    """Verify depth → per_device_batch mapping."""
    assert CatalystConfig(depth=4).per_device_batch == 16
    assert CatalystConfig(depth=6).per_device_batch == 16
    assert CatalystConfig(depth=7).per_device_batch == 8
    assert CatalystConfig(depth=8).per_device_batch == 8
    assert CatalystConfig(depth=10).per_device_batch == 4
