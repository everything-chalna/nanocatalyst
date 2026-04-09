"""Data loading utilities for Catalyst Transformer training."""
from __future__ import annotations

import numpy as np


def load_parquet(path: str) -> dict[str, np.ndarray]:
    """Load a parquet file into numpy arrays.

    Supports both local paths and gs:// GCS paths (via gcsfs + pyarrow).

    Returns:
        {"input_ids": np.ndarray[N, T], "loss_mask": np.ndarray[N, T]}
        where N = number of samples, T = sequence length
    """
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    if path.startswith("gs://"):
        import gcsfs
        fs = gcsfs.GCSFileSystem()
        table = pq.read_table(path, filesystem=fs, columns=["input_ids", "loss_mask"])
    else:
        table = pq.read_table(path, columns=["input_ids", "loss_mask"])

    # Use Arrow-native flatten + reshape (avoids slow to_pylist())
    seq_len = len(table["input_ids"][0].as_py())
    n_samples = len(table)

    input_ids = pc.list_flatten(table["input_ids"]).to_numpy().astype(np.int32)
    input_ids = input_ids.reshape(n_samples, seq_len)

    loss_mask = pc.list_flatten(table["loss_mask"]).to_numpy().astype(np.int32)
    loss_mask = loss_mask.reshape(n_samples, seq_len)

    return {"input_ids": input_ids, "loss_mask": loss_mask}


def make_batches(
    data: dict[str, np.ndarray],
    batch_size: int,
    rng: np.random.Generator,
    shuffle: bool = True,
) -> list[dict[str, np.ndarray]]:
    """Create batches from loaded data.

    Shuffles at epoch level (if shuffle=True), drops remainder.

    Args:
        data: {"input_ids": [N, T], "loss_mask": [N, T]}
        batch_size: total batch size (across all devices)
        rng: numpy random generator for shuffling
        shuffle: whether to shuffle indices

    Returns:
        List of dicts, each {"input_ids": [B, T], "loss_mask": [B, T]}
    """
    n = data["input_ids"].shape[0]
    indices = np.arange(n)
    if shuffle:
        rng.shuffle(indices)

    for start in range(0, n - batch_size + 1, batch_size):
        idx = indices[start:start + batch_size]
        yield {
            "input_ids": data["input_ids"][idx],
            "loss_mask": data["loss_mask"][idx],
        }


def shard_batch(batch: dict[str, np.ndarray], n_devices: int) -> dict[str, np.ndarray]:
    """Reshape batch for pmap: (B, ...) -> (n_devices, B//n_devices, ...).

    Args:
        batch: {"input_ids": [B, T], "loss_mask": [B, T]}
        n_devices: number of devices (e.g., 8 for TPU v5p-8)

    Returns:
        Same keys but with leading device dimension added.
    """
    return {
        k: v.reshape(n_devices, v.shape[0] // n_devices, *v.shape[1:])
        for k, v in batch.items()
    }
