"""Download pretrained checkpoints from HuggingFace Hub."""
from __future__ import annotations

from pathlib import Path


def download_checkpoint(
    repo_id: str = "everythingchalna/nanocatalyst",
    revision: str = "main",
    cache_dir: str | None = None,
) -> Path:
    """Download a pretrained checkpoint from HuggingFace Hub.

    Returns the local directory path containing config.json, params/, and tokenizer files.

    Requires: pip install -e ".[hub]"
    """
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise ImportError(
            "huggingface-hub is required. Install with: pip install -e '.[hub]'"
        )

    local_dir = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        cache_dir=cache_dir,
    )
    local_path = Path(local_dir)

    config_path = local_path / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"config.json not found in {local_path}")

    return local_path


def load_config_from_hub(
    repo_id: str = "everythingchalna/nanocatalyst",
    revision: str = "main",
    cache_dir: str | None = None,
):
    """Download checkpoint and load CatalystConfig."""
    from catalyst.config import CatalystConfig

    local_path = download_checkpoint(repo_id=repo_id, revision=revision, cache_dir=cache_dir)
    return CatalystConfig.load(local_path / "config.json"), local_path
