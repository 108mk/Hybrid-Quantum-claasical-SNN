"""Datasets as 28 x 28 greyscale arrays in [0, 1], downloaded with torchvision.

The 2023 notebooks read local files that are not in the repository. Their
public sources, as used here:

=============  ===========================================================
name           source and conversion
=============  ===========================================================
mnist          MNIST, as distributed
fashionmnist   Fashion-MNIST, as distributed
kmnist         Kuzushiji-MNIST (10 classes). The notebooks' file names say
               Kuzushiji-49; the 10-class set is the one torchvision ships.
cifar10        CIFAR-10, ITU-R 601 luma, bilinear resize 32 -> 28
imagenette     Imagenette (10 ImageNet classes, 160 px release), luma,
               centre crop to a square, bilinear resize to 28. A stand-in:
               the notebooks' "INET" file is of unknown origin.
=============  ===========================================================

torchvision verifies the checksum of every archive it downloads. The converted
arrays are cached as ``<root>/processed/<name>.npz``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

DATASETS = ("mnist", "fashionmnist", "kmnist", "cifar10", "imagenette")
IMAGE_SIDE = 28

# The five classes each notebook keeps (``if arr2[i] in [...]``): the last five
# for MNIST and Fashion-MNIST, the first five for the others.
TASK_CLASSES = {
    "mnist": (5, 6, 7, 8, 9),
    "fashionmnist": (5, 6, 7, 8, 9),
    "kmnist": (0, 1, 2, 3, 4),
    "cifar10": (0, 1, 2, 3, 4),
    "imagenette": (0, 1, 2, 3, 4),
}


def _resize_grey(batch_uint8_rgb: np.ndarray) -> np.ndarray:
    """(N, H, W, 3) uint8 -> (N, 28, 28) float32 in [0, 1]."""
    import torch
    import torch.nn.functional as F

    luma = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    grey = (batch_uint8_rgb.astype(np.float32) / 255.0) @ luma
    resized = F.interpolate(
        torch.from_numpy(grey)[:, None], size=(IMAGE_SIDE, IMAGE_SIDE),
        mode="bilinear", antialias=True, align_corners=False,
    )
    return resized[:, 0].clamp(0.0, 1.0).numpy()


def _mnist_like(cls, root: Path) -> dict[str, np.ndarray]:
    out = {}
    for split, train in (("train", True), ("test", False)):
        ds = cls(str(root), train=train, download=True)
        out[f"{split}_x"] = ds.data.numpy().astype(np.float32) / 255.0
        out[f"{split}_y"] = ds.targets.numpy().astype(np.int64)
    return out


def _cifar10(root: Path) -> dict[str, np.ndarray]:
    from torchvision.datasets import CIFAR10

    out = {}
    for split, train in (("train", True), ("test", False)):
        ds = CIFAR10(str(root), train=train, download=True)
        out[f"{split}_x"] = _resize_grey(ds.data)
        out[f"{split}_y"] = np.asarray(ds.targets, dtype=np.int64)
    return out


def _imagenette(root: Path) -> dict[str, np.ndarray]:
    from PIL import Image
    from torchvision.datasets import Imagenette

    out = {}
    for split, tv_split in (("train", "train"), ("test", "val")):
        try:
            ds = Imagenette(str(root), split=tv_split, size="160px", download=False)
        except RuntimeError:
            ds = Imagenette(str(root), split=tv_split, size="160px", download=True)
        images = np.empty((len(ds), IMAGE_SIDE, IMAGE_SIDE), dtype=np.float32)
        labels = np.empty(len(ds), dtype=np.int64)
        for index in range(len(ds)):
            image, label = ds[index]
            image = image.convert("L")
            side = min(image.size)
            left, top = (image.width - side) // 2, (image.height - side) // 2
            image = image.crop((left, top, left + side, top + side))
            image = image.resize((IMAGE_SIDE, IMAGE_SIDE), Image.BILINEAR)
            images[index] = np.asarray(image, dtype=np.float32) / 255.0
            labels[index] = label
        out[f"{split}_x"], out[f"{split}_y"] = images, labels
    return out


def load(name: str, root: str | Path) -> dict[str, np.ndarray]:
    """Return ``train_x, train_y, test_x, test_y`` for ``name``; download on first use."""
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose from {DATASETS}")
    root = Path(root)
    cache = root / "processed" / f"{name}.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as stored:
            return {key: stored[key] for key in stored.files}

    raw = root / name
    raw.mkdir(parents=True, exist_ok=True)
    if name == "cifar10":
        arrays = _cifar10(raw)
    elif name == "imagenette":
        arrays = _imagenette(raw)
    else:
        from torchvision import datasets

        cls = {"mnist": datasets.MNIST, "fashionmnist": datasets.FashionMNIST, "kmnist": datasets.KMNIST}[name]
        arrays = _mnist_like(cls, raw)

    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **arrays)
    return arrays


def select_classes(x: np.ndarray, y: np.ndarray, classes: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Keep the samples of ``classes`` and relabel them 0, 1, ... in the order given."""
    lookup = np.full(int(y.max()) + 1, -1, dtype=np.int64)
    lookup[list(classes)] = np.arange(len(classes))
    keep = lookup[y] >= 0
    return x[keep], lookup[y[keep]]


def subsample(x: np.ndarray, y: np.ndarray, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A random subset of at most ``n`` samples."""
    if len(x) <= n:
        return x, y
    index = np.sort(rng.choice(len(x), size=n, replace=False))
    return x[index], y[index]
