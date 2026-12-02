"""StemFX: Pretrained mixing-style inference and FX chain prediction.

Public API::

    import stemfx

    model = stemfx.load()                              # downloads default checkpoint
    emb   = model.embed(stems)                    # L2-normalized 512-d embedding
    chain = model.transfer(orig_emb, target_emb)       # multiafx-format per-stem chain
    res   = model.transfer_audio(stems_a, stems_b)     # bundled audio + chain
"""

from typing import Optional as _Optional

import torch as _torch

from stemfx.api import StemFX, TransferResult
from stemfx.encoder import BSFiLMEncoder
from stemfx.generator import FXChainGenerator
from stemfx.model import StemFX as StemFXNet
from stemfx.tokenizer import FXChainTokenizer
from stemfx.weights import (
    resolve_checkpoint,
    default_checkpoint_path,
)

__version__ = "0.2.0"

__all__ = [
    "load",
    "StemFX",
    "TransferResult",
    "BSFiLMEncoder",
    "FXChainGenerator",
    "FXChainTokenizer",
    "StemFXNet",
    "default_checkpoint_path",
    "__version__",
]


def load(
    checkpoint: _Optional[str] = None,
    device: _Optional[str] = None,
) -> StemFX:
    """Load the default paper StemFX model.

    Args:
        checkpoint: Local path to a StemFX ``.pt`` checkpoint.
            If ``None``, downloads the default paper checkpoint from
            HuggingFace Hub on first call (cached afterwards). Checkpoints
            must be compatible with PyTorch weights-only loading.
        device: Torch device string (``"cuda"``, ``"cuda:0"``, ``"cpu"``, …).
            Defaults to ``"cuda"`` if available else ``"cpu"``.
    Returns:
        :class:`StemFX` ready for inference.
    """
    ckpt_path = resolve_checkpoint(checkpoint)
    if device is None:
        device = "cuda" if _torch.cuda.is_available() else "cpu"
    dev = _torch.device(device)

    ckpt = _torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError("Expected a StemFX checkpoint with model_state_dict")
    args = ckpt.get("args", {}) or {}
    if not isinstance(args, dict):
        raise ValueError("Checkpoint args must be a dictionary")
    if args.get("sample_rate", 44100) != 44100:
        raise ValueError("StemFX requires 44.1 kHz input")
    if not args.get("no_film", False) and args.get("feature_dim", 64) != 64:
        raise ValueError("FiLM checkpoints must use 64 mixing features")

    tokenizer = FXChainTokenizer()

    net = StemFXNet(
        encoder_dim=args.get("encoder_dim", 512),
        feature_dim=args.get("feature_dim", 64),
        n_mels=args.get("n_mels", 80),
        n_fft=args.get("n_fft", 2048),
        hop_length=args.get("hop_length", 512),
        sample_rate=args.get("sample_rate", 44100),
        use_film=not args.get("no_film", False),
        encoder_backbone=args.get("encoder_backbone", "cnn") or "cnn",
        vocab_size=tokenizer.vocab_size,
        hidden_dim=args.get("hidden_dim", 512),
        num_layers=args.get("num_layers", 6),
        num_heads=args.get("num_heads", 8),
        feedforward_dim=args.get("feedforward_dim", 2048),
        dropout=0.0,
        max_seq_len=args.get("max_seq_len", 512),
        pad_token_idx=tokenizer.pad_token_idx,
    )
    state_dict = ckpt["model_state_dict"]
    for key in list(state_dict):
        if key.startswith("generator.value_head."):
            del state_dict[key]
    net.load_state_dict(state_dict, strict=True)
    net.to(dev).eval()

    return StemFX(net=net, tokenizer=tokenizer, device=dev)
