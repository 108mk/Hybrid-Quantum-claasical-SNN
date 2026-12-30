"""The heads trained on the frozen 128 spiking features.

``classical`` and the three quantum heads share one shape: Linear(128, 5),
``tanh(.) * pi / 2``, a 5-to-5 middle map, Linear(5, 5). They differ only in the
middle map, which is what the comparison is about.

A fifth model, ``snn``, is not built here: it is the pre-trained spiking
network with its own Linear(128, 5) classifier, which is the model the 2023
test-bench notebooks call "classical".
"""

from __future__ import annotations

import math
from typing import Callable

import torch
from torch import nn

from . import circuits

N_QUBITS = 5
Q_DELTA = 0.01  # initial spread of the circuit weights, as in the notebooks


class DressedClassicalNet(nn.Module):
    """The notebooks' classical control, with ``width = 5`` to match the five qubits.

    As in the notebooks there is no non-linearity between ``mid_net`` and
    ``post_net``; the two compose to one affine map.
    """

    def __init__(self, n_features: int = 128, width: int = N_QUBITS, n_classes: int = 5):
        super().__init__()
        self.pre_net = nn.Linear(n_features, width)
        self.mid_net = nn.Linear(width, width)
        self.post_net = nn.Linear(width, n_classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        angles = torch.tanh(self.pre_net(features)) * math.pi / 2.0
        return self.post_net(self.mid_net(angles))


class DressedQuantumNet(nn.Module):
    """Linear(128, n), tanh * pi / 2, a variational circuit, Linear(n, classes)."""

    def __init__(
        self,
        circuit: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        n_weights: int,
        n_features: int = 128,
        n_qubits: int = N_QUBITS,
        n_classes: int = 5,
    ):
        super().__init__()
        self.circuit = circuit
        self.pre_net = nn.Linear(n_features, n_qubits)
        self.q_params = nn.Parameter(Q_DELTA * torch.randn(n_weights))
        self.post_net = nn.Linear(n_qubits, n_classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        angles = torch.tanh(self.pre_net(features)) * math.pi / 2.0
        expectations = self.circuit(angles.to(circuits.RDTYPE), self.q_params)
        return self.post_net(expectations.to(features.dtype))


def _quantum_2023() -> nn.Module:
    # 45 weights are allocated, as in the notebooks; the circuit reads the first 20.
    return DressedQuantumNet(circuits.circuit_2023, circuits.n_weights_declared(N_QUBITS, 2))


def _quantum_declared() -> nn.Module:
    return DressedQuantumNet(circuits.circuit_declared, circuits.n_weights_declared(N_QUBITS, 2))


def _quantum_mari() -> nn.Module:
    return DressedQuantumNet(circuits.circuit_mari, circuits.n_weights_mari(N_QUBITS, 6))


SNN = "snn"   # the pre-trained network's own classifier; evaluated, not re-trained

# name -> (constructor, parameters that can change the output, one-line description)
# The counts are checked in tests/test_heads.py. The 2023 head allocates 720
# parameters; 25 circuit weights are never read, 129 pre_net parameters feed the
# ignored input and 5 post_net weights multiply the readout that is always zero.
HEADS: dict[str, tuple[Callable[[], nn.Module], int, str]] = {
    "classical": (DressedClassicalNet, 705, "the notebooks' classical head: 128-5, tanh, 5-5, 5-5"),
    "quantum_2023": (_quantum_2023, 720 - 25 - 129 - 5,
                     "the circuit exactly as the 2023 notebooks code it (720 parameters allocated)"),
    "quantum_declared": (_quantum_declared, 645 + 45 + 30,
                         "a two-layer circuit that uses all 45 weights the notebooks allocate"),
    "quantum_mari": (_quantum_mari, 645 + 30 + 30, "the dressed circuit of Mari et al. (arXiv:1912.08278), depth 6"),
}


# every evaluated model -> (trainable parameters after the backbone, description)
MODELS: dict[str, tuple[int, str]] = {
    SNN: (645, "the pre-trained spiking network with its own Linear(128, 5) classifier"),
    **{name: (count, text) for name, (_, count, text) in HEADS.items()},
}


def build_head(name: str) -> nn.Module:
    return HEADS[name][0]()
