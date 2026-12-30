"""The five test-time noise families of the 2023 notebooks, vectorised.

Definitions follow ``noise-mixing-daatsets/data_create_*.ipynb``. An image is
repeated for ``n_steps`` time steps; salt-and-pepper, Gaussian, Rayleigh and
uniform noise are drawn independently for every time step, Perlin noise once
per image. Nothing is clipped afterwards, as in the notebooks.

``level`` means:

=========  ==============================================================
snp        probability p: a pixel becomes 0 with probability p and 1 with
           probability p, so a fraction 2p of the pixels is replaced
gauss      variance of the additive zero-mean Gaussian (sigma = sqrt(level))
rayleigh   scale of the additive Rayleigh noise
uniform    upper end of the additive uniform noise on [0, level]
perlin     number of gradient cells per side of the additive Perlin texture
=========  ==============================================================
"""

from __future__ import annotations

import numpy as np

_FINE = [round(0.01 * k, 2) for k in range(1, 10)]
_COARSE = [round(0.1 * k, 1) for k in range(1, 10)]

NOISE_LEVELS: dict[str, list[float]] = {
    "snp": _FINE + _COARSE[:5],
    "gauss": _FINE + _COARSE,
    "rayleigh": _FINE + _COARSE,
    "uniform": _FINE + _COARSE,
    "perlin": [1, 7, 14],
}


def perlin_textures(angles: np.ndarray, side: int = 28) -> np.ndarray:
    """Perlin textures from gradient angles of shape (N, res + 1, res + 1).

    A batched form of ``generate_perlin_noise_2d`` in the notebooks (the
    function is P. Vigier's ``perlin-numpy``); ``side`` must be a multiple of
    ``res``. Returns (N, side, side) with values in about [-1, 1].
    """
    res = angles.shape[1] - 1
    if side % res:
        raise ValueError("side must be a multiple of the resolution")
    cell = side // res
    coords = (np.arange(side) * (res / side)) % 1.0
    gx, gy = np.meshgrid(coords, coords, indexing="ij")           # (side, side)
    grad = np.stack([np.cos(angles), np.sin(angles)], axis=-1)     # (N, res+1, res+1, 2)

    def corner(sub: np.ndarray) -> np.ndarray:
        return sub.repeat(cell, axis=1).repeat(cell, axis=2)       # (N, side, side, 2)

    g00, g10 = corner(grad[:, :-1, :-1]), corner(grad[:, 1:, :-1])
    g01, g11 = corner(grad[:, :-1, 1:]), corner(grad[:, 1:, 1:])
    n00 = gx * g00[..., 0] + gy * g00[..., 1]
    n10 = (gx - 1) * g10[..., 0] + gy * g10[..., 1]
    n01 = gx * g01[..., 0] + (gy - 1) * g01[..., 1]
    n11 = (gx - 1) * g11[..., 0] + (gy - 1) * g11[..., 1]

    def fade(t: np.ndarray) -> np.ndarray:
        return 6 * t**5 - 15 * t**4 + 10 * t**3

    tx, ty = fade(gx), fade(gy)
    n0 = n00 * (1 - tx) + tx * n10
    n1 = n01 * (1 - tx) + tx * n11
    return np.sqrt(2) * ((1 - ty) * n0 + ty * n1)


def apply_noise(images: np.ndarray, kind: str, level: float, n_steps: int, rng: np.random.Generator) -> np.ndarray:
    """(N, 28, 28) images -> (N, n_steps, 28, 28) float32 sequences with noise added."""
    sequences = np.repeat(images[:, None].astype(np.float32), n_steps, axis=1)
    shape = sequences.shape
    if kind == "clean":
        return sequences
    if kind == "snp":
        draw = rng.random(shape, dtype=np.float32)
        sequences[draw < level] = 0.0
        sequences[draw > 1.0 - level] = 1.0
        return sequences
    if kind == "gauss":
        return sequences + np.float32(np.sqrt(level)) * rng.standard_normal(shape, dtype=np.float32)
    if kind == "rayleigh":
        return sequences + rng.rayleigh(level, shape).astype(np.float32)
    if kind == "uniform":
        return sequences + np.float32(level) * rng.random(shape, dtype=np.float32)
    if kind == "perlin":
        res = int(level)
        angles = 2 * np.pi * rng.random((shape[0], res + 1, res + 1))
        return sequences + perlin_textures(angles, side=shape[-1]).astype(np.float32)[:, None]
    raise ValueError(f"unknown noise kind {kind!r}")


def conditions() -> list[tuple[str, float]]:
    """Every (kind, level) pair evaluated, starting with the clean test set."""
    out: list[tuple[str, float]] = [("clean", 0.0)]
    for kind, levels in NOISE_LEVELS.items():
        out.extend((kind, float(level)) for level in levels)
    return out
