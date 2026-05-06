"""Default checkpoint download utilities (HuggingFace Hub)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional


# Default model location on HuggingFace Hub.
# Set to the actual repo before release.
DEFAULT_REPO = "anonymous/stemfx-bsfilm"
DEFAULT_FILENAME = "best_checkpoint.pt"


def default_checkpoint_path(
    cache_dir: Optional[str] = None,
    revision: str = "main",
) -> str:
    """Return a local path to the default StemFX checkpoint.

    Downloads from HuggingFace Hub on first call; subsequent calls hit cache.

    Args:
        cache_dir: Override HF cache directory. Defaults to ``$HF_HOME`` /
            ``~/.cache/huggingface``.
        revision: Git revision (branch, tag, or commit SHA) on the HF repo.

    Returns:
        Absolute path to the cached checkpoint file.
    """
    repo_id = os.environ.get("STEMFX_HF_REPO", DEFAULT_REPO)
    filename = os.environ.get("STEMFX_HF_FILENAME", DEFAULT_FILENAME)

    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        revision=revision,
        cache_dir=cache_dir,
    )


def resolve_checkpoint(
    checkpoint: Optional[str | os.PathLike] = None,
) -> str:
    """Resolve a checkpoint reference to a local file path.

    Accepts:
    - ``None``: download default checkpoint from HuggingFace Hub.
    - Local path (``str`` or ``Path``): returned as-is after existence check.
    """
    if checkpoint is None:
        return default_checkpoint_path()
    p = Path(checkpoint).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    return str(p)
