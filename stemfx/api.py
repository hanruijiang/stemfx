"""High-level public API for StemFX.

Two user-facing operations:

* :py:meth:`StemFX.embed` — produce an L2-normalized 512-d mixing-style
  embedding from a pre-separated stems dict.
* :py:meth:`StemFX.transfer` / :py:meth:`StemFX.transfer_audio` —
  predict a per-stem FX chain (multiafx-format) from a pair of embeddings,
  optionally rendering audio with the predicted chain.

Both run the default StemFX paper checkpoint loaded via :py:func:`load`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from stemfx.model import StemFX as _StemFXNet
from stemfx.tokenizer import FXChainTokenizer


SAMPLE_RATE = 44100
SEGMENT_SECONDS = 10.0
SEGMENT_SAMPLES = int(SAMPLE_RATE * SEGMENT_SECONDS)
STEM_NAMES = ("vocals", "bass", "drums", "other")

# Pre-separated stems at 44.1 kHz, in channels-first layout.
StemDict = Dict[str, torch.Tensor]


# --------------------------------------------------------------------------- #
#  TransferResult
# --------------------------------------------------------------------------- #
@dataclass
class TransferResult:
    """Bundle of audio + chain returned by :py:meth:`StemFX.transfer_audio`."""
    audio: Dict[str, torch.Tensor]                    # processed stems (2, T) at 44.1 kHz
    chain: Dict[str, List[Dict]]                      # multiafx-format per-stem chain
    mix: torch.Tensor                                 # downmix (2, T)
    sample_rate: int = SAMPLE_RATE

    def pretty(self) -> str:
        """One-line-per-effect, human-readable summary."""
        lines: List[str] = []
        for stem in STEM_NAMES:
            steps = self.chain.get(stem, [])
            if not steps:
                lines.append(f"  {stem}: (no FX)")
                continue
            chunks = []
            for step in steps:
                eff = step["effect"]
                params = ", ".join(
                    f"{k}={_fmt(v)}" for k, v in step.get("params", {}).items()
                )
                chunks.append(f"{eff}({params})" if params else eff)
            lines.append(f"  {stem}: " + " → ".join(chunks))
        return "\n".join(lines)


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.3g}"
    return str(v)


# --------------------------------------------------------------------------- #
#  StemFX
# --------------------------------------------------------------------------- #
class StemFX:
    """High-level inference wrapper for the StemFX paper model.

    Construct via :py:func:`stemfx.load`.
    """

    def __init__(
        self,
        net: _StemFXNet,
        tokenizer: FXChainTokenizer,
        device: torch.device,
    ):
        self._net = net.eval()
        self._tokenizer = tokenizer
        self._device = device

    # ------------------------------------------------------------------ embed
    def embed(self, source: StemDict | Sequence[StemDict]) -> torch.Tensor:
        """Compute the L2-normalized mixing-style embedding.

        Args:
            source: One of
              - dict with keys ``vocals``, ``bass``, ``drums``, ``other``
                (each a (2, T) float32 tensor at 44.1 kHz);
              - a non-empty sequence of such dictionaries for batched embedding.

        Returns:
            ``torch.Tensor`` of shape ``(D,)`` for a single source, or
            ``(B, D)`` for a sequence.
        """
        single = isinstance(source, dict)
        if single:
            items = [source]
        elif isinstance(source, Sequence) and not isinstance(source, (str, bytes, bytearray)):
            items = list(source)
        else:
            raise TypeError("Expected pre-separated stems or a sequence of stems dictionaries")
        if not items:
            raise ValueError("Embedding batch cannot be empty")

        stems_list = [self._to_stems(s) for s in items]
        stems_batch = {
            k: torch.stack([d[k] for d in stems_list], dim=0).to(self._device)
            for k in STEM_NAMES
        }

        with torch.no_grad():
            emb = self._net._encode_stems(stems_batch)
            emb = F.normalize(emb, p=2, dim=-1)
        return emb[0] if single else emb

    # ---------------------------------------------------------------- transfer
    def transfer(
        self,
        orig_emb: torch.Tensor,
        target_emb: torch.Tensor,
        max_length: Optional[int] = None,
    ) -> Dict[str, List[Dict]]:
        """Predict a per-stem FX chain from a pair of embeddings.

        Both inputs must be L2-normalized (as produced by :py:meth:`embed`).
        Single embeddings are accepted; shape (D,) is auto-batched.

        Returns a dict matching the :py:class:`multiafx.FXChain` input format::

            {
                "vocals": [{"effect": "...", "params": {...}}, ...],
                "bass":   [...],
                "drums":  [...],
                "other":  [...],
            }
        """
        if orig_emb.dim() == 1:
            orig_emb = orig_emb.unsqueeze(0)
        if target_emb.dim() == 1:
            target_emb = target_emb.unsqueeze(0)
        if orig_emb.ndim != 2 or target_emb.ndim != 2:
            raise ValueError("embeddings must have shape (D,) or (1, D)")
        if orig_emb.shape != target_emb.shape:
            raise ValueError("embedding shapes must match")
        if orig_emb.shape[0] != 1:
            raise NotImplementedError("transfer() currently supports batch size 1")
        if orig_emb.shape[1] != self._net.encoder_dim:
            raise ValueError(f"expected embedding dimension {self._net.encoder_dim}")

        return self._predict_chain(
            orig_emb.to(self._device),
            target_emb.to(self._device),
            max_length=max_length,
        )

    # ----------------------------------------------------------- transfer_audio
    def transfer_audio(
        self,
        orig: StemDict,
        target: StemDict,
        *,
        normalize_loudness: bool = True,
        target_lufs: float = -23.0,
        max_length: Optional[int] = None,
    ) -> TransferResult:
        """End-to-end: embed both inputs, predict chain, render audio.

        The chain is applied to the **original** pre-separated stems. When ``normalize_loudness`` is true
        each output stem and the downmix are normalized to ``target_lufs``.
        """
        orig_stems = self._to_stems(orig)
        target_stems = self._to_stems(target)

        with torch.no_grad():
            orig_batch = {k: v.unsqueeze(0).to(self._device) for k, v in orig_stems.items()}
            tgt_batch = {k: v.unsqueeze(0).to(self._device) for k, v in target_stems.items()}
            emb_orig = F.normalize(self._net._encode_stems(orig_batch), p=2, dim=-1)
            emb_tgt = F.normalize(self._net._encode_stems(tgt_batch), p=2, dim=-1)

        chain = self._predict_chain(emb_orig, emb_tgt, max_length=max_length)

        # Apply chain to the original inference segments via multiafx.
        from multiafx import FXChain
        processed: Dict[str, torch.Tensor] = {}
        for stem in STEM_NAMES:
            audio_np = orig_stems[stem].cpu().numpy().astype(np.float32)
            steps = chain.get(stem, [])
            if steps:
                fx = FXChain(steps)
                audio_np = fx(audio_np, SAMPLE_RATE)
            processed[stem] = torch.from_numpy(np.ascontiguousarray(audio_np, dtype=np.float32))

        if normalize_loudness:
            processed = {k: _loudness_normalize(v, target_lufs) for k, v in processed.items()}

        mix = sum(processed.values())
        if normalize_loudness:
            mix = _loudness_normalize(mix, target_lufs)
        peak = mix.abs().max()
        if peak > 0.95:
            mix = mix * (0.95 / peak)

        return TransferResult(audio=processed, chain=chain, mix=mix, sample_rate=SAMPLE_RATE)

    # ============================================================= internals
    def _to_stems(self, source: StemDict) -> StemDict:
        """Validate and prepare four pre-separated stems at 44.1 kHz."""
        if not isinstance(source, dict):
            raise TypeError("Expected a dictionary of pre-separated stems")
        stems = {}
        for name in STEM_NAMES:
            if name not in source:
                raise KeyError(f"stems dict missing required key {name!r}")
            stems[name] = _ensure_segment(source[name])
        return stems

    @torch.no_grad()
    def _predict_chain(
        self,
        emb_orig: torch.Tensor,        # (1, D), L2-normalized
        emb_tgt: torch.Tensor,         # (1, D), L2-normalized
        max_length: Optional[int],
    ) -> Dict[str, List[Dict]]:
        tokens = self._net.generator.generate(
            torch.cat([emb_orig, emb_tgt], dim=1),
            max_length=max_length,
            bos_token_idx=self._tokenizer.bos_token_idx,
            eos_token_idx=self._tokenizer.eos_token_idx,
        )
        meta = self._tokenizer.decode_fx_chain(tokens)
        out: Dict[str, List[Dict]] = {s: [] for s in STEM_NAMES}
        for stem, data in (meta.get("stems") or {}).items():
            if stem in out:
                out[stem] = list(data.get("fx_chain", []))
        return out


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #
def _ensure_segment(audio: torch.Tensor) -> torch.Tensor:
    """Crop/pad to exactly 10 s, ensure stereo float32."""
    if not isinstance(audio, torch.Tensor):
        raise TypeError("Each stem must be a torch.Tensor")
    if audio.ndim not in (1, 2) or audio.numel() == 0:
        raise ValueError("Each stem must be non-empty with shape (T,) or (C, T)")
    if audio.is_complex():
        raise ValueError("Stem audio must be real-valued")
    audio = audio.detach().to(dtype=torch.float32)
    if not torch.isfinite(audio).all():
        raise ValueError("Stem audio must contain only finite values")
    if audio.dim() == 1:
        audio = audio.unsqueeze(0).repeat(2, 1)
    if audio.shape[0] == 1:
        audio = audio.repeat(2, 1)
    elif audio.shape[0] > 2:
        audio = audio[:2]
    T = audio.shape[1]
    if T >= SEGMENT_SAMPLES:
        return audio[:, :SEGMENT_SAMPLES]
    return torch.nn.functional.pad(audio, (0, SEGMENT_SAMPLES - T))


def _loudness_normalize(audio: torch.Tensor, target_lufs: float = -23.0) -> torch.Tensor:
    import pyloudnorm as pyln
    meter = pyln.Meter(SAMPLE_RATE)
    audio_np = audio.cpu().numpy().astype(np.float32)
    integrated = meter.integrated_loudness(audio_np.T)
    if not np.isfinite(integrated) or integrated < -70:
        return audio
    out = pyln.normalize.loudness(audio_np.T, integrated, target_lufs).T
    return torch.from_numpy(out.astype(np.float32))
