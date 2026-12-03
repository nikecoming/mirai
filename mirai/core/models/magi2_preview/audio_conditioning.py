"""Experimental fixed audio in the released MAGI-2 Preview audio stream."""

from __future__ import annotations

from pathlib import Path
import subprocess

import numpy as np
import torch
from torch.nn import functional as F


def load_audio_for_vae(path: Path, *, token_count: int, token_fps: int, hop: int) -> torch.Tensor:
    """Read stereo PCM on the inverse of SandAI's output resampling clock."""
    if not path.is_file():
        raise FileNotFoundError(f"MAGI-2 conditioning audio is missing at {path}.")
    rate = token_fps * hop
    try:
        result = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0",
             "-t", str(token_count / token_fps), "-ac", "2", "-ar", str(rate),
             "-c:a", "pcm_f32le", "-f", "f32le", "pipe:1"],
            capture_output=True, check=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("FFmpeg is required to read MAGI-2 conditioning audio.") from exc
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"Could not read the first audio stream in {path}.") from exc
    samples = np.frombuffer(result.stdout, dtype="<f4")
    if not samples.size or samples.size % 2 or not np.isfinite(samples).all():
        raise ValueError(f"MAGI-2 conditioning audio must contain finite, non-empty samples: {path}.")
    target = int(token_count) * int(hop)
    waveform = torch.from_numpy(samples.reshape(-1, 2)[:target].T.copy())
    return F.pad(waveform, (0, target - waveform.shape[-1])).unsqueeze(0)


@torch.inference_mode()
def encode_audio_condition(
    path: Path, *, vae_path: Path, token_count: int, device: str,
) -> torch.Tensor:
    from mirai.vendors.magi2_preview.pipeline.audio_decoder import SAAudioFeatureExtractor

    # The released codec hop is 2048 at 44.1 kHz. An input resample to 51.2 kHz
    # represents one codec hop per 25 Hz Preview audio token. SandAI inverts
    # this mapping in its output decoder (441/512 resampling ratio).
    waveform = load_audio_for_vae(path, token_count=token_count, token_fps=25, hop=2048)
    codec = SAAudioFeatureExtractor(str(vae_path), device=device)
    if codec.sample_rate != 44100 or codec.downsampling_ratio != 2048:
        raise ValueError("MAGI-2 A2V requires the released Stable Audio Open codec geometry.")
    mean = codec.encode(waveform.to(device), posterior_mean=True)
    if mean.shape != (1, 64, token_count) or not bool(torch.isfinite(mean).all()):
        raise ValueError(f"MAGI-2 audio encoder returned invalid latents of shape {tuple(mean.shape)}.")
    return mean.float().transpose(1, 2).contiguous()
