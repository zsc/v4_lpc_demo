from __future__ import annotations

import math

import torch


def make_default_dictionary(
    k: int, atom_len: int, device: torch.device, dtype: torch.dtype, seed: int = 0
) -> torch.Tensor:
    """
    Create a small, fixed dictionary of short atoms (kernels) for CSC.

    Returns d: [K, atom_len] with unit L2 norm per atom.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if atom_len <= 1:
        raise ValueError("atom_len must be > 1")

    g = torch.Generator(device=device)
    g.manual_seed(seed)

    t = torch.arange(atom_len, device=device, dtype=dtype)
    t0 = (atom_len - 1) / 2.0
    tt = (t - t0) / (atom_len / 6.0)
    gauss = torch.exp(-0.5 * tt * tt)

    atoms = []
    num_imp = max(2, k // 8)
    for i in range(num_imp):
        atom = torch.zeros(atom_len, device=device, dtype=dtype)
        pos = int(round(i * (atom_len - 1) / max(1, num_imp - 1)))
        atom[pos] = 1.0
        atoms.append(atom)

    remaining = k - len(atoms)
    for idx in range(remaining):
        freq = torch.rand((), generator=g, device=device, dtype=dtype) * 0.45 + 0.02
        phase = torch.rand((), generator=g, device=device, dtype=dtype) * 2.0 * math.pi
        decay = torch.rand((), generator=g, device=device, dtype=dtype) * 0.15 + 0.02
        env = gauss * torch.exp(-decay * (t / atom_len))
        atom = env * torch.cos(2.0 * math.pi * freq * t + phase)
        atoms.append(atom)

    d = torch.stack(atoms, dim=0)[:k]
    d = d / (torch.linalg.vector_norm(d, dim=-1, keepdim=True).clamp_min(1e-8))
    return d

