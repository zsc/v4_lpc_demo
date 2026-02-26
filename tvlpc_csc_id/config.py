from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class RunConfig:
    input_wav: str
    output_dir: str

    sr_target: int = 16000
    frame_len: int = 512
    hop_len: int = 128
    window: Literal["hann"] = "hann"

    p: int = 16
    q: int = 0

    K: int = 32
    atom_len: int = 64
    dict_path: str | None = None

    lambda_s: float = 0.02
    lambda_tv_a: float = 0.1
    lambda_tv_b: float = 0.05
    lambda_u_l2: float = 0.0

    outer_iters: int = 5
    csc_iters: int = 50
    tv_admm_iters: int = 50
    rho: float = 1.0
    eps_stable: float = 1e-3

    block_frames: int = 0  # 0 means process all frames at once

    device: str = "cuda"
    dtype: str = "float32"
    seed: int = 0

    save_s: bool = True
    save_u: bool = False
    save_residual: bool = False
    stability_proj: bool = True
    enable_html_report: bool = True
    html_title: str = "TV-LPC/ARMA + CSC Report"
