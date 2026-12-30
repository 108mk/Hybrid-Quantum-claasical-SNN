"""The noise families: agreement with the notebooks' definitions."""

import numpy as np
import pytest

from qsnn import noise


def _notebook_perlin(shape, res, angles):
    """``generate_perlin_noise_2d`` from the notebooks, with the random angles passed in."""
    def f(t):
        return 6 * t**5 - 15 * t**4 + 10 * t**3

    delta = (res[0] / shape[0], res[1] / shape[1])
    d = (shape[0] // res[0], shape[1] // res[1])
    grid = np.mgrid[0:res[0]:delta[0], 0:res[1]:delta[1]].transpose(1, 2, 0) % 1
    gradients = np.dstack((np.cos(angles), np.sin(angles)))
    g00 = gradients[0:-1, 0:-1].repeat(d[0], 0).repeat(d[1], 1)
    g10 = gradients[1:, 0:-1].repeat(d[0], 0).repeat(d[1], 1)
    g01 = gradients[0:-1, 1:].repeat(d[0], 0).repeat(d[1], 1)
    g11 = gradients[1:, 1:].repeat(d[0], 0).repeat(d[1], 1)
    n00 = np.sum(grid * g00, 2)
    n10 = np.sum(np.dstack((grid[:, :, 0] - 1, grid[:, :, 1])) * g10, 2)
    n01 = np.sum(np.dstack((grid[:, :, 0], grid[:, :, 1] - 1)) * g01, 2)
    n11 = np.sum(np.dstack((grid[:, :, 0] - 1, grid[:, :, 1] - 1)) * g11, 2)
    t = f(grid)
    n0 = n00 * (1 - t[:, :, 0]) + t[:, :, 0] * n10
    n1 = n01 * (1 - t[:, :, 0]) + t[:, :, 0] * n11
    return np.sqrt(2) * ((1 - t[:, :, 1]) * n0 + t[:, :, 1] * n1)


@pytest.mark.parametrize("res", [1, 7, 14])
def test_perlin_matches_the_notebook_function(res):
    rng = np.random.default_rng(res)
    angles = 2 * np.pi * rng.random((6, res + 1, res + 1))
    batched = noise.perlin_textures(angles, side=28)
    for k in range(len(angles)):
        assert np.allclose(batched[k], _notebook_perlin((28, 28), (res, res), angles[k]), atol=1e-12)


def test_level_grid_is_the_notebooks_grid():
    assert noise.NOISE_LEVELS["snp"] == [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.2, 0.3, 0.4, 0.5]
    assert noise.NOISE_LEVELS["gauss"][-1] == 0.9 and len(noise.NOISE_LEVELS["gauss"]) == 18
    assert noise.NOISE_LEVELS["perlin"] == [1, 7, 14]
    assert len(noise.conditions()) == 1 + 14 + 18 * 3 + 3


def test_noise_statistics():
    rng = np.random.default_rng(0)
    images = np.full((200, 28, 28), 0.5, dtype=np.float32)

    clean = noise.apply_noise(images, "clean", 0.0, 10, rng)
    assert clean.shape == (200, 10, 28, 28) and np.all(clean == 0.5)

    snp = noise.apply_noise(images, "snp", 0.1, 10, rng)
    assert abs((snp == 0).mean() - 0.1) < 0.005 and abs((snp == 1).mean() - 0.1) < 0.005

    gauss = noise.apply_noise(images, "gauss", 0.4, 10, rng) - 0.5
    assert abs(gauss.var() - 0.4) < 0.01 and abs(gauss.mean()) < 0.01
    # independent draws at every time step
    assert abs(np.corrcoef(gauss[:, 0].ravel(), gauss[:, 1].ravel())[0, 1]) < 0.01

    uniform = noise.apply_noise(images, "uniform", 0.6, 10, rng) - 0.5
    assert uniform.min() >= 0 and uniform.max() <= 0.6 and abs(uniform.mean() - 0.3) < 0.005

    rayleigh = noise.apply_noise(images, "rayleigh", 0.2, 10, rng) - 0.5
    assert abs(rayleigh.mean() - 0.2 * np.sqrt(np.pi / 2)) < 0.005

    perlin = noise.apply_noise(images, "perlin", 7, 10, rng) - 0.5
    assert np.all(perlin[:, 0] == perlin[:, 5])       # one texture per image, shared by all steps
