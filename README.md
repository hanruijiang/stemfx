# StemFX: Learning Mixing Style Representations via Autoregressive FX Chain Prediction on Source-Separated Stems

**Yuan-Chiao Cheng, Jui-Te Wu, Brian Chen, Yen-Tung Yeh, Yu-Hua Chen, Yi-Hsuan Yang**

Inference-only adaptation of the implementation of the ISMIR 2026 paper *"StemFX: Learning
Mixing Style Representations via Autoregressive FX Chain Prediction on
Source-Separated Stems"*.

[**Paper**](https://arxiv.org/abs/2607.15634) &nbsp;|&nbsp;
[**Demo**](https://barry-mir.github.io/stemfx-demo/) &nbsp;|&nbsp;
[**Weights**](https://huggingface.co/barry-mir/stemfx-bsfilm)

[![arXiv](https://img.shields.io/badge/arXiv-2607.15634-b31b1b)](https://arxiv.org/abs/2607.15634)
[![Code License: MIT](https://img.shields.io/badge/code%20license-MIT-blue)](https://github.com/barry-mir/stemfx/blob/main/LICENSE)
[![Paper License: CC BY 4.0](https://img.shields.io/badge/paper%20license-CC%20BY%204.0-lightgrey)](https://creativecommons.org/licenses/by/4.0/)

StemFX is a paired encoder–decoder for music mixing:

* **BSFiLM Encoder** — Band-split CNN with FiLM conditioning + temporal
  attention pooling. Maps a 4-stem 10-second audio segment to a single
  L2-normalized 512-d embedding capturing mixing style.
* **FX Chain Generator** — A 6-layer transformer decoder that, given a
  pair of (original, target) embeddings, autoregressively emits a
  per-stem FX chain in [multiafx](https://github.com/barry-mir/multiafx)
  format. The chain can be applied to the original stems to render a new
  mix in the target style.

This inference-only repository supports mixing-style embeddings, FX-chain
prediction, and audio rendering with the pretrained StemFX checkpoint.

## Install

```bash
pip install .
```

Python 3.10+ is required. The StemFX checkpoint is downloaded from the
Hugging Face Hub on first use. For mixed audio, the bundled SCNet separator
downloads its pretrained checkpoint (~214 MB) on first use and caches it
under `~/.cache/stemfx` (override with `STEMFX_CACHE_DIR`).
Pre-separated stems bypass SCNet. Install the SoX executable for rendering
SoX-based effects (for example, `sudo apt install sox` on Debian/Ubuntu or
`brew install sox` on macOS). Keep the multiafx registry version compatible
with the checkpoint: changing effect names or parameter ranges can change
its token vocabulary and decoding.

## Inference

```python
import soundfile as sf
import torch
import stemfx

model = stemfx.load()  # CUDA if available, otherwise CPU

# Mixing-style embeddings (512 dimensions, L2-normalized).
emb_a = model.embed("song_a.wav")
emb_b = model.embed("song_b.wav")

# Predict a per-stem multiafx FX chain.
chain = model.transfer(emb_a, emb_b)

# Predict and render the FX chain.
result = model.transfer_audio("song_a.wav", "song_b.wav")
print(result.pretty())
sf.write("transferred.wav", result.mix.detach().cpu().numpy().T,
         result.sample_rate)

# Or supply pre-separated stems at 44.1 kHz, in (channels, samples) format.
stems = {}
for name in ("vocals", "bass", "drums", "other"):
    audio, sr = sf.read(f"{name}.wav", dtype="float32", always_2d=True)
    if sr != 44100:
        raise ValueError("Stems must be sampled at 44.1 kHz")
    stems[name] = torch.from_numpy(audio.T.copy())
embedding = model.embed(stems)

# Optional: use your own compatible checkpoints.
# model = stemfx.load(checkpoint="best_checkpoint.pt", device="cpu",
#                     scnet_model="scnet.ckpt", scnet_config="scnet.yaml")
```

The inference wrapper crops or pads each stem to 10 seconds at 44.1 kHz.
`embed()` accepts a single source or a non-empty sequence of sources.
FX prediction uses greedy decoding with quantized parameter tokens.
The optional `max_length` counts generated tokens after BOS and defaults to
at most 512, bounded by the checkpoint's positional encoding capacity.
`transfer_audio` renders that segment and returns a `TransferResult`:

| Field | Description |
| --- | --- |
| `audio` | Dict of per-stem rendered audio tensors |
| `chain` | Per-stem FX chain in multiafx format |
| `mix` | Stereo downmix tensor |
| `sample_rate` | 44100 |
| `pretty()` | Human-readable FX chain summary |

To run inference tests:

```bash
pip install -e ".[dev]"
pytest
# Optional checkpoint-backed tests:
STEMFX_TEST_CKPT=/path/to/best_checkpoint.pt pytest
```

## Repository layout

- `stemfx/api.py`, `stemfx/__init__.py`: public inference API and model loading.
- `stemfx/model.py`, `encoder.py`, `generator.py`: model architecture and generation.
- `stemfx/mixing_features.py`, `tokenizer.py`, `normalization.py`: feature extraction and FX decoding.
- `stemfx/separator.py`, `_scnet_infer.py`, `weights.py`, `third_party/`: source separation and checkpoint management.
- `tests/`: inference smoke tests.

## Citation

```bibtex
@inproceedings{cheng2026stemfx,
  title     = {{StemFX}: Learning Mixing Style Representations via Autoregressive
               {FX} Chain Prediction on Source-Separated Stems},
  author    = {Cheng, Yuan-Chiao and Wu, Jui-Te and Chen, Brian and
               Yeh, Yen-Tung and Chen, Yu-Hua and Yang, Yi-Hsuan},
  booktitle = {Proceedings of the 27th International Society for Music
               Information Retrieval Conference (ISMIR)},
  address   = {Abu Dhabi, UAE},
  year      = {2026},
  eprint    = {2607.15634},
  archivePrefix = {arXiv},
  primaryClass  = {eess.AS},
}
```

## License

- **Code** (this repository): [MIT](LICENSE).
- **Paper** and accompanying documentation: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
