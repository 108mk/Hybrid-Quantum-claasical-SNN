"""Pre-training of the spiking backbone, training of the heads, noisy evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import heads as heads_module
from . import noise
from .spiking import SpikingBackbone


@dataclass(frozen=True)
class Config:
    """Settings of one run. Defaults follow the 2023 notebooks where they state one."""

    n_steps: int = 10            # time steps an image is presented for (notebooks: 10)
    dt: float = 0.01             # length of a time step (notebooks: 0.01)
    n_hidden: int = 128          # spiking units (notebooks: 128)
    batch_size: int = 32         # notebooks: 32
    lr: float = 1e-3             # Adam default, as in the notebooks
    n_train: int = 5000          # training images, shared by backbone and heads (notebooks: datalength = 5000)
    backbone_epochs: int = 30    # notebooks: 30
    head_epochs: int = 40        # notebooks: up to 100, with no stated stopping rule
    eval_chunk: int = 1000

    def as_dict(self) -> dict:
        return asdict(self)


def derive_seed(*parts: int) -> int:
    """A reproducible 32-bit seed from a tuple of integers."""
    return int(np.random.SeedSequence(list(parts)).generate_state(1)[0])


def to_sequences(images: np.ndarray | torch.Tensor, n_steps: int) -> torch.Tensor:
    """(N, 28, 28) images -> (N, n_steps, 784): the same image at every time step."""
    flat = torch.as_tensor(images, dtype=torch.float32).reshape(len(images), 1, -1)
    return flat.expand(-1, n_steps, -1)


def _epochs(n: int, batch_size: int, n_epochs: int, generator: torch.Generator):
    for epoch in range(n_epochs):
        order = torch.randperm(n, generator=generator)
        yield epoch, [order[start : start + batch_size] for start in range(0, n, batch_size)]


def pretrain_backbone(x: np.ndarray, y: np.ndarray, n_classes: int, cfg: Config, seed: int):
    """Train Linear-spiking-pool-Linear end to end; return the backbone and its training curve."""
    torch.manual_seed(derive_seed(seed, 1))
    backbone = SpikingBackbone(x[0].size, cfg.n_hidden, n_classes, cfg.dt)
    generator = torch.Generator().manual_seed(derive_seed(seed, 2))
    optimiser = torch.optim.Adam(backbone.parameters(), lr=cfg.lr)
    x_t, y_t = torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y)
    curve = []
    backbone.train()
    for epoch, batches in _epochs(len(x_t), cfg.batch_size, cfg.backbone_epochs, generator):
        loss_sum = correct = 0.0
        for index in batches:
            logits = backbone(to_sequences(x_t[index], cfg.n_steps), generator=generator)
            loss = F.cross_entropy(logits, y_t[index])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            loss_sum += loss.item() * len(index)
            correct += (logits.argmax(1) == y_t[index]).sum().item()
        curve.append({"epoch": epoch + 1, "loss": loss_sum / len(x_t), "accuracy": correct / len(x_t)})
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    backbone.eval()
    return backbone, curve


def train_head(name: str, backbone: SpikingBackbone, x: np.ndarray, y: np.ndarray, cfg: Config, seed: int):
    """Train one head on the frozen backbone's features; return the head and its curve.

    The features are recomputed for every batch, so the head sees fresh spike
    noise at every step, as in the notebooks.
    """
    torch.manual_seed(derive_seed(seed, 3))   # same initial seed for every head
    head = heads_module.build_head(name)
    generator = torch.Generator().manual_seed(derive_seed(seed, 4))
    optimiser = torch.optim.Adam(head.parameters(), lr=cfg.lr)
    x_t, y_t = torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y)
    curve = []
    head.train()
    for epoch, batches in _epochs(len(x_t), cfg.batch_size, cfg.head_epochs, generator):
        loss_sum = correct = 0.0
        for index in batches:
            with torch.no_grad():
                features = backbone.features(to_sequences(x_t[index], cfg.n_steps), generator=generator)
            logits = head(features)
            loss = F.cross_entropy(logits, y_t[index])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            loss_sum += loss.item() * len(index)
            correct += (logits.argmax(1) == y_t[index]).sum().item()
        curve.append({"epoch": epoch + 1, "loss": loss_sum / len(x_t), "accuracy": correct / len(x_t)})
    head.eval()
    return head, curve


@torch.no_grad()
def evaluate(backbone: SpikingBackbone, heads: dict[str, torch.nn.Module], x: np.ndarray, y: np.ndarray,
             cfg: Config, seed: int) -> list[dict]:
    """Accuracy of every model on the clean test set and on every noise condition.

    ``heads`` are the trained heads; the backbone's own classifier is added as
    ``snn``. For one condition the noisy images and the backbone's spikes are
    drawn once and shared by all models, so differences between them are paired.
    """
    heads = {heads_module.SNN: backbone.classifier, **heads}
    rows = []
    for number, (kind, level) in enumerate(noise.conditions()):
        rng = np.random.default_rng(derive_seed(seed, 6, number))
        generator = torch.Generator().manual_seed(derive_seed(seed, 7, number))
        correct = {name: 0 for name in heads}
        for start in range(0, len(x), cfg.eval_chunk):
            chunk = noise.apply_noise(x[start : start + cfg.eval_chunk], kind, level, cfg.n_steps, rng)
            sequences = torch.from_numpy(chunk).reshape(len(chunk), cfg.n_steps, -1)
            features = backbone.features(sequences, generator=generator)
            labels = y[start : start + cfg.eval_chunk]
            for name, head in heads.items():
                correct[name] += int((head(features).argmax(1).numpy() == labels).sum())
        for name in heads:
            rows.append({"model": name, "noise": kind, "level": level,
                         "accuracy": correct[name] / len(x), "n_test": len(x)})
    return rows
