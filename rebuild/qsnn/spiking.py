"""Spiking activation used by the 2023 notebooks, re-implemented without the library.

The notebooks wrap a ReLU in ``pytorch_spiking.SpikingActivation`` (Nengo,
version 0.1.0) with ``spiking_aware_training=True`` and ``dt=0.01`` and follow it
with ``TemporalAvgPool``. This module reproduces that behaviour exactly:

* forward pass: each neuron integrates ``rate * dt`` into a voltage, emits
  ``floor(voltage)`` spikes per step and keeps the remainder; the output of a
  step is ``n_spikes / dt``;
* the initial voltage is uniform on [0, 1), drawn afresh on every call;
* backward pass: the gradient of the base activation (a straight-through
  estimator), which is what the library calls spiking-aware training.

``tests/test_spiking.py`` checks this implementation against the library when
the library is installed.

With the notebooks' settings (10 steps of ``dt = 0.01``, a constant input) a
neuron of rate ``r < 10`` emits one spike with probability ``0.1 * r`` and none
otherwise, so each pooled feature is ``10 * Bernoulli(0.1 * r)``: an unbiased
one-bit estimate of the rate. This is a non-leaky integrate-and-fire neuron
with rate coding, not a leaky integrate-and-fire neuron.
"""

from __future__ import annotations

import torch
from torch import nn


class SpikingActivation(nn.Module):
    """Spiking version of ``activation`` for inputs of shape (batch, steps, units)."""

    def __init__(self, activation: nn.Module, dt: float = 0.01):
        super().__init__()
        self.activation = activation
        self.dt = dt

    def forward(self, inputs: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        rates = self.activation(inputs)
        with torch.no_grad():
            voltage = torch.rand(
                inputs.shape[0], inputs.shape[2], dtype=inputs.dtype, generator=generator
            )
            increments = rates * self.dt
            spikes = []
            for step in range(inputs.shape[1]):
                voltage = voltage + increments[:, step]
                n_spikes = torch.floor(voltage)
                voltage = voltage - n_spikes
                spikes.append(n_spikes)
            spikes = torch.stack(spikes, dim=1) / self.dt
        # Value of the spikes, gradient of the base activation.
        return rates + (spikes - rates).detach()


class TemporalAvgPool(nn.Module):
    """Average over the time dimension."""

    def __init__(self, dim: int = 1):
        super().__init__()
        self.dim = dim

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs.mean(dim=self.dim)


class SpikingBackbone(nn.Module):
    """The notebooks' network: Linear(784, 128), spiking ReLU, temporal average, Linear.

    ``features`` returns the 128 pooled values that the heads are trained on;
    ``forward`` adds the linear classifier used for pre-training.
    """

    def __init__(self, n_inputs: int = 784, n_hidden: int = 128, n_classes: int = 5, dt: float = 0.01):
        super().__init__()
        self.dense = nn.Linear(n_inputs, n_hidden)
        self.spiking = SpikingActivation(nn.ReLU(), dt=dt)
        self.pool = TemporalAvgPool()
        self.classifier = nn.Linear(n_hidden, n_classes)

    def features(self, sequences: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        return self.pool(self.spiking(self.dense(sequences), generator=generator))

    def forward(self, sequences: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        return self.classifier(self.features(sequences, generator=generator))
