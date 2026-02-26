from __future__ import annotations

from pathlib import Path

import torch
import torchaudio


def load_audio_mono(path: str, sr_target: int, device: torch.device) -> tuple[torch.Tensor, int]:
    wav, sr = torchaudio.load(path)
    wav = wav.to(device)
    if wav.ndim != 2:
        raise ValueError(f"Expected audio tensor shape [C, N], got {tuple(wav.shape)}")
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != sr_target:
        wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=sr_target)
        sr = sr_target
    wav = wav.squeeze(0)
    return wav, sr


def save_wav(path: str, audio: torch.Tensor, sr: int) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if audio.ndim != 1:
        raise ValueError(f"Expected mono audio shape [N], got {tuple(audio.shape)}")
    x = audio.detach().cpu().unsqueeze(0)
    torchaudio.save(str(out_path), x, sample_rate=sr)

