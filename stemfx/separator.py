"""SCNet-based source separator.

Splits a stereo mixture into 4 stems: vocals, bass, drums, other.

The SCNet model and its loading utilities live in
``third_party/Music-Source-Separation-Training`` (a git submodule).
This module is added to ``sys.path`` lazily when ``SCNetSeparator`` is constructed.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch


def _ensure_scnet_path(scnet_dir: Optional[str] = None) -> str:
    """Locate the Music-Source-Separation-Training source tree.

    Resolution order:
    1. Explicit ``scnet_dir`` argument.
    2. ``STEMFX_SCNET_DIR`` environment variable.
    3. ``third_party/Music-Source-Separation-Training`` next to this package.
    """
    if scnet_dir is None:
        scnet_dir = os.environ.get("STEMFX_SCNET_DIR")
    if scnet_dir is None:
        repo_root = Path(__file__).resolve().parent.parent
        scnet_dir = str(repo_root / "third_party" / "Music-Source-Separation-Training")
    if not os.path.isdir(scnet_dir):
        raise FileNotFoundError(
            f"SCNet source not found at {scnet_dir!r}. "
            "Initialize the third_party submodule "
            "(`git submodule update --init`) or set STEMFX_SCNET_DIR."
        )
    if scnet_dir not in sys.path:
        sys.path.insert(0, scnet_dir)
    return scnet_dir


class SCNetSeparator:
    """Wrapper around SCNet for in-memory stereo→4-stem separation."""

    STEMS = ("vocals", "bass", "drums", "other")

    def __init__(
        self,
        model_path: str,
        config_path: str,
        device: str = "cuda",
        scnet_dir: Optional[str] = None,
    ):
        _ensure_scnet_path(scnet_dir)

        from utils.settings import get_model_from_config
        from utils.model_utils import load_start_checkpoint

        model, config = get_model_from_config("scnet_masked", config_path)
        checkpoint = torch.load(model_path, weights_only=False, map_location="cpu")

        class _Args:
            model_type = "scnet_masked"
            start_check_point = model_path
            lora_checkpoint_loralib = None

        load_start_checkpoint(_Args(), model, checkpoint, type_="inference")

        self.model = model.to(device).eval()
        self.config = config
        self.device = device
        self.sample_rate = config.audio.get("sample_rate", 44100)

    @torch.no_grad()
    def separate(self, audio) -> Dict[str, torch.Tensor]:
        """Separate stereo audio into a dict of 4 stems.

        Args:
            audio: ``torch.Tensor`` or ``np.ndarray`` of shape (2, T) or (T,).

        Returns:
            ``{stem_name: torch.FloatTensor (2, T)}``
        """
        from utils.model_utils import demix
        from utils.audio_utils import normalize_audio, denormalize_audio

        if isinstance(audio, torch.Tensor):
            audio_np = audio.detach().cpu().numpy()
        else:
            audio_np = np.asarray(audio)
        if audio_np.ndim == 1:
            audio_np = np.stack([audio_np, audio_np], axis=0)

        norm_params = None
        if self.config.inference.get("normalize", False):
            audio_np, norm_params = normalize_audio(audio_np)

        waveforms = demix(
            self.config,
            self.model,
            audio_np,
            self.device,
            model_type="scnet_masked",
            pbar=False,
        )

        if norm_params is not None:
            for stem in waveforms:
                waveforms[stem] = denormalize_audio(waveforms[stem], norm_params)

        return {
            stem: torch.from_numpy(waveforms[stem]).float()
            for stem in self.STEMS
        }
