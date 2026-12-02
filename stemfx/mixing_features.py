"""
Mixing feature extraction for inference.
"""

import logging

import torch
import torch.nn.functional as F
import torchaudio


# =============================================================================
# Mixing Feature Extraction
# =============================================================================

class MixingFeatureExtractor:
    """Extract interpretable mixing features from audio stems."""

    def __init__(
        self,
        sample_rate=44100,
        n_fft=1024,
        hop_length=256,
        n_mels=128,
    ):
        """
        Args:
            sample_rate: Audio sample rate
            n_fft: FFT size
            hop_length: Hop length for STFT
            n_mels: Number of mel bands
        """
        self.sr = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels

        # Mel spectrogram transform
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            power=2.0
        )

    def extract_all_features(self, stems_dict):
        """
        Extract all mixing features from separated stems.

        Args:
            stems_dict: Dict with keys ['vocals', 'bass', 'drums', 'other']
                       Each value is tensor of shape (2, T) for stereo

        Returns:
            features: Dict of extracted features
        """
        features = {}

        # Compute mixture by summing all stems
        mixture = sum(stems_dict.values())  # (2, T)

        # Per-stem features
        for stem_name, stem_audio in stems_dict.items():
            features[f'{stem_name}_dynamics'] = self.extract_dynamics(stem_audio)
            features[f'{stem_name}_spectral'] = self.extract_spectral(stem_audio)
            features[f'{stem_name}_stereo'] = self.extract_stereo(stem_audio)

        # Relative loudness (stem vs mixture)
        mix_loudness = self.compute_loudness(mixture)
        for stem_name, stem_audio in stems_dict.items():
            stem_loudness = self.compute_loudness(stem_audio)
            features[f'{stem_name}_rel_loudness'] = stem_loudness - mix_loudness

        # Inter-stem masking
        features['masking'] = self.extract_masking(stems_dict)

        # Flatten all features into a single vector
        feature_vector = self._flatten_features(features)

        return feature_vector

    def extract_dynamics(self, audio):
        """Extract dynamics features: RMS, crest factor, loudness."""
        # audio: (2, T) stereo
        features = []

        # RMS
        rms = torch.sqrt(torch.mean(audio ** 2, dim=-1))  # (2,)
        # Ensure rms is 1D
        if rms.dim() > 1:
            rms = rms.squeeze()
        features.append(rms)

        # Crest factor
        peak = torch.max(torch.abs(audio), dim=-1)[0]  # (2,)
        # Ensure peak is 1D
        if peak.dim() > 1:
            peak = peak.squeeze()
        crest = 20 * torch.log10(peak / (rms + 1e-8))
        features.append(crest)

        # Loudness (simplified LUFS approximation)
        loudness = self.compute_loudness(audio)
        # loudness is a scalar tensor, expand to (2,) for stereo
        loudness_stereo = torch.tensor([loudness.item(), loudness.item()], device=audio.device)
        features.append(loudness_stereo)  # Repeat for stereo

        return torch.cat(features)  # (6,)

    def extract_spectral(self, audio):
        """
        Extract spectral features.

        Returns low, mid and high band energy, tilt, and flatness.
        """
        # Move mel_transform to same device as audio
        if self.mel_transform.spectrogram.window.device != audio.device:
            self.mel_transform = self.mel_transform.to(audio.device)

        # Compute mel spectrogram
        mel_spec = self.mel_transform(audio)  # (2, n_mels, T)
        mel_spec_db = 10 * torch.log10(mel_spec + 1e-10)

        # Average over time and channels
        mel_energy = mel_spec_db.mean(dim=(0, 2))  # (n_mels,)

        # 3-band energy + tilt + flatness (5 features)
        # Spectral statistics
        low_band_bound = mel_energy.shape[0] // 4
        high_band_bound = mel_energy.shape[0] // 4 * 3
        low_energy = mel_energy[:low_band_bound].mean()  # Low frequencies
        mid_energy = mel_energy[low_band_bound:high_band_bound].mean()  # Mid frequencies
        high_energy = mel_energy[high_band_bound:].mean()  # High frequencies

        # Spectral tilt (slope of energy across frequency)
        freq_bins = torch.arange(self.n_mels, dtype=torch.float32, device=audio.device)
        # Handle case where mel_energy is constant (would cause NaN in corrcoef)
        if mel_energy.std() < 1e-6:
            tilt = torch.tensor(0.0, device=audio.device)
        else:
            tilt = torch.corrcoef(torch.stack([freq_bins, mel_energy]))[0, 1]

        # Spectral flatness (geometric mean / arithmetic mean)
        flatness = torch.exp(torch.mean(torch.log(mel_spec + 1e-10))) / (torch.mean(mel_spec) + 1e-10)

        features = torch.tensor([low_energy, mid_energy, high_energy, tilt, flatness], device=audio.device)
        return features  # (5,)

    def extract_stereo(self, audio):
        """Extract stereo features: ILD, correlation, MSR."""
        L, R = audio[0], audio[1]  # (T,)

        # ILD (Inter-channel Level Difference)
        rms_L = torch.sqrt(torch.mean(L ** 2))
        rms_R = torch.sqrt(torch.mean(R ** 2))
        ild = 20 * torch.log10(rms_L / (rms_R + 1e-8))

        # Correlation
        L_centered = L - L.mean()
        R_centered = R - R.mean()
        corr = (L_centered * R_centered).sum() / (
            torch.sqrt((L_centered ** 2).sum() * (R_centered ** 2).sum()) + 1e-8
        )

        # Mid-Side Ratio (MSR)
        mid = (L + R) / 2
        side = (L - R) / 2
        E_mid = torch.mean(mid ** 2)
        E_side = torch.mean(side ** 2)
        msr = E_side / (E_mid + 1e-8)

        features = torch.tensor([ild, corr, msr], device=L.device)
        return features  # (3,)

    def extract_masking(self, stems_dict):
        """Extract inter-stem masking features."""
        # Move mel_transform to correct device (use first stem's device)
        first_stem_audio = next(iter(stems_dict.values()))
        if self.mel_transform.spectrogram.window.device != first_stem_audio.device:
            self.mel_transform = self.mel_transform.to(first_stem_audio.device)

        # Compute mel spectrograms for all stems
        stem_mels = {}
        for stem_name, stem_audio in stems_dict.items():
            mel = self.mel_transform(stem_audio)  # (2, n_mels, T)
            stem_mels[stem_name] = mel.mean(dim=0)  # Average channels: (n_mels, T)

        # Compute masking dominance for each stem
        masking_features = []
        stem_names = ['vocals', 'bass', 'drums', 'other']

        for i, stem_name in enumerate(stem_names):
            stem_energy = stem_mels[stem_name]  # (n_mels, T)

            # Max energy from other stems
            other_energies = [stem_mels[name] for j, name in enumerate(stem_names) if j != i]
            max_other = torch.stack(other_energies).max(dim=0)[0]  # (n_mels, T)

            # Dominance margin
            dominance = stem_energy - max_other

            # Masking indicator (sigmoid-based)
            beta, tau = 0.0, 1.0
            masking = torch.sigmoid((beta - dominance) / tau)

            # Average masking across time and frequency
            avg_masking = masking.mean()
            masking_features.append(avg_masking)

        return torch.stack(masking_features)  # (4,)

    def compute_loudness(self, audio):
        """Simplified LUFS loudness computation."""
        # K-weighting approximation (simplified)
        rms = torch.sqrt(torch.mean(audio ** 2))
        loudness = -0.691 + 10 * torch.log10(rms ** 2 + 1e-10)
        return loudness

    def _flatten_features(self, features):
        """Flatten feature dict into a single vector."""
        vectors = []
        device = None
        for key in sorted(features.keys()):
            feat = features[key]
            if isinstance(feat, torch.Tensor):
                vectors.append(feat.flatten())
                if device is None:
                    device = feat.device
            else:
                if device is None:
                    device = torch.device('cpu')  # Default to CPU if no tensor yet
                vectors.append(torch.tensor([feat], device=device))

        result = torch.cat(vectors)

        # Clamp extreme values to prevent overflow
        # Replace inf/-inf with large finite values
        result = torch.clamp(result, min=-100.0, max=100.0)

        # Replace NaN with zeros (NaN can occur for silent/corrupted audio)
        # torch.clamp doesn't handle NaN, so we must replace it explicitly
        if torch.isnan(result).any():
            nan_mask = torch.isnan(result)
            nan_count = nan_mask.sum().item()
            logging.getLogger(__name__).warning(
                "%s NaN values in mixing features; replacing with zero", nan_count
            )
            result = torch.where(nan_mask, torch.zeros_like(result), result)

        # Final sanity check
        if torch.isinf(result).any():
            raise ValueError(
                f"Inf detected in features after clamping! This should not happen.\n"
                f"Feature values: {result}"
            )

        return result
