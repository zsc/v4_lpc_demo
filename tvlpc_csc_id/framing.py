from __future__ import annotations

import math

import torch


def hann_window(frame_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.hann_window(frame_len, periodic=True, device=device, dtype=dtype)


def frame_signal(
    y: torch.Tensor, frame_len: int, hop_len: int, window: torch.Tensor
) -> tuple[torch.Tensor, int]:
    if y.ndim != 1:
        raise ValueError(f"Expected y shape [N], got {tuple(y.shape)}")
    if window.shape != (frame_len,):
        raise ValueError(f"Expected window shape {(frame_len,)}, got {tuple(window.shape)}")
    if hop_len <= 0 or frame_len <= 0:
        raise ValueError("frame_len and hop_len must be positive")

    n = y.shape[0]
    if n < frame_len:
        pad = frame_len - n
        y = torch.nn.functional.pad(y, (0, pad))
        n = y.shape[0]

    if n == frame_len:
        num_frames = 1
    else:
        num_frames = 1 + math.ceil((n - frame_len) / hop_len)
    total_len = (num_frames - 1) * hop_len + frame_len
    if total_len > n:
        y = torch.nn.functional.pad(y, (0, total_len - n))

    frames = y.unfold(0, frame_len, hop_len).contiguous()
    frames = frames * window[None, :]
    return frames, total_len


def overlap_add(
    frames: torch.Tensor, hop_len: int, window: torch.Tensor, total_len: int
) -> torch.Tensor:
    if frames.ndim != 2:
        raise ValueError(f"Expected frames shape [T, N], got {tuple(frames.shape)}")
    t, n = frames.shape
    if window.shape != (n,):
        raise ValueError(f"Expected window shape {(n,)}, got {tuple(window.shape)}")
    if total_len < (t - 1) * hop_len + n:
        raise ValueError("total_len too small for given frames/hop_len")

    y = torch.zeros(total_len, device=frames.device, dtype=frames.dtype)
    wsum = torch.zeros(total_len, device=frames.device, dtype=frames.dtype)
    w = window
    w2 = w * w
    for idx in range(t):
        start = idx * hop_len
        y[start : start + n] += frames[idx] * w
        wsum[start : start + n] += w2
    y = y / (wsum + 1e-8)
    return y
