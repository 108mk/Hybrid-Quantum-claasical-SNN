"""Batched state-vector simulation of the variational circuits, in PyTorch.

The 2023 notebooks call a PennyLane ``default.qubit`` node once per sample.
Here the weight-dependent part of a circuit is built once per call as a
``2^n x 2^n`` unitary and applied to the whole batch, so training takes
seconds; ``tests/test_circuits.py`` checks each circuit against PennyLane.

Three circuits, all on ``n`` qubits with a Pauli-Z readout on every qubit:

``circuit_2023``
    The circuit exactly as the notebooks define it: Hadamards, an RZ data
    embedding, then for every pair ``j < i`` the block
    CNOT(j, i) RZ(w) RX(w') CNOT(j, i) with the rotations on qubit ``i``.
    It consumes ``n (n - 1)`` weights (20 for ``n = 5``), although the
    notebooks allocate 45. Two properties follow from the gate layout and are
    asserted in the tests: the readout on qubit 0 is zero for every input and
    every weight, and input feature 0 reaches no readout.

``circuit_declared``
    A reconstruction that uses the parameter count the notebooks declare,
    ``depth * n (n - 1) + (depth - 1) * n`` (45 for ``n = 5``, ``depth = 2``):
    the pair block is applied ``depth`` times with one RX per qubit between
    consecutive applications. Every readout and every input is live. This is
    an interpretation made in 2026, not a circuit that was run in 2023.

``circuit_mari``
    The dressed circuit of Mari et al., "Transfer learning in hybrid
    classical-quantum neural networks" (arXiv:1912.08278), from which the
    notebooks take their structure and names: Hadamards, an RY data
    embedding, then ``depth`` layers of a CNOT ladder followed by one RY per
    qubit. Included as an independently designed reference.

Conventions: qubit 0 is the most significant bit of a basis index, as in
PennyLane. RZ(t) = exp(-i t Z / 2), RX(t) = exp(-i t X / 2), RY(t) = exp(-i t Y / 2).
"""

from __future__ import annotations

import math
from functools import lru_cache

import torch

CDTYPE = torch.complex128
RDTYPE = torch.float64


def n_weights_2023(n: int) -> int:
    """Weights the 2023 circuit actually consumes."""
    return n * (n - 1)


def n_weights_declared(n: int, depth: int) -> int:
    """Weights the notebooks allocate, all of which ``circuit_declared`` uses."""
    return depth * n * (n - 1) + (depth - 1) * n


def n_weights_mari(n: int, depth: int) -> int:
    return depth * n


class _Tables:
    """Index tables for ``n`` qubits: bit values, Z signs and the X / CNOT permutations."""

    def __init__(self, n: int):
        self.n = n
        index = torch.arange(2**n)
        self.bits = torch.stack([(index >> (n - 1 - k)) & 1 for k in range(n)])       # (n, 2^n)
        self.z = (1 - 2 * self.bits).to(RDTYPE)                                        # (n, 2^n), +1 / -1
        self.flip = [index ^ (1 << (n - 1 - k)) for k in range(n)]                      # X on qubit k
        self.cnot = [[torch.where(self.bits[c] == 1, self.flip[t], index) if c != t else index
                      for t in range(n)] for c in range(n)]


@lru_cache(maxsize=None)
def _tables(n: int) -> _Tables:
    return _Tables(n)


# Gates acting on the left of a matrix whose columns are states: M -> G M.

def _cnot(matrix: torch.Tensor, control: int, target: int, t: _Tables) -> torch.Tensor:
    return matrix[t.cnot[control][target]]


def _rz(matrix: torch.Tensor, theta: torch.Tensor, wire: int, t: _Tables) -> torch.Tensor:
    return torch.polar(torch.ones_like(t.z[wire]), -0.5 * theta * t.z[wire])[:, None] * matrix


def _rx(matrix: torch.Tensor, theta: torch.Tensor, wire: int, t: _Tables) -> torch.Tensor:
    return torch.cos(theta / 2) * matrix - 1j * torch.sin(theta / 2) * matrix[t.flip[wire]]


def _ry(matrix: torch.Tensor, theta: torch.Tensor, wire: int, t: _Tables) -> torch.Tensor:
    return torch.cos(theta / 2) * matrix + torch.sin(theta / 2) * (t.z[wire][:, None] * matrix)[t.flip[wire]]


def _pair_block(matrix: torch.Tensor, weights: torch.Tensor, t: _Tables) -> torch.Tensor:
    """The notebooks' ``entangling_layer``: n (n - 1) weights."""
    index = 0
    for i in range(1, t.n):
        for j in range(i):
            matrix = _cnot(matrix, j, i, t)
            matrix = _rz(matrix, weights[index], i, t)
            matrix = _rx(matrix, weights[index + 1], i, t)
            matrix = _cnot(matrix, j, i, t)
            index += 2
    return matrix


def _identity(t: _Tables) -> torch.Tensor:
    return torch.eye(2**t.n, dtype=CDTYPE)


def _readout(states: torch.Tensor, unitary: torch.Tensor, t: _Tables) -> torch.Tensor:
    """Apply ``unitary`` to a batch of states (rows) and return <Z> on every qubit."""
    out = states @ unitary.transpose(0, 1)
    probs = out.real**2 + out.imag**2
    return probs @ t.z.transpose(0, 1)


def _embed_rz(x: torch.Tensor, t: _Tables) -> torch.Tensor:
    """Hadamard on every qubit, then RZ(x_k) on qubit k; rows are states."""
    phase = -0.5 * (x.to(RDTYPE) @ t.z)
    return torch.polar(torch.full_like(phase, 1.0 / math.sqrt(2.0**t.n)), phase)


def _embed_ry(x: torch.Tensor, t: _Tables) -> torch.Tensor:
    """Hadamard on every qubit, then RY(x_k) on qubit k; rows are states."""
    half = x.to(RDTYPE) / 2
    amp0 = (torch.cos(half) - torch.sin(half)) / math.sqrt(2.0)       # amplitude of |0> on each qubit
    amp1 = (torch.cos(half) + torch.sin(half)) / math.sqrt(2.0)       # amplitude of |1>
    per_qubit = torch.where(t.bits.bool()[None], amp1[:, :, None], amp0[:, :, None])   # (batch, n, 2^n)
    return per_qubit.prod(dim=1).to(CDTYPE)


# ---------------------------------------------------------------------------
# circuits: x is (batch, n) angles, weights is a flat vector; output (batch, n)
# ---------------------------------------------------------------------------

def circuit_2023(x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    t = _tables(x.shape[1])
    weights = weights.to(RDTYPE)
    unitary = _pair_block(_identity(t), weights[: n_weights_2023(t.n)], t)
    return _readout(_embed_rz(x, t), unitary, t)


def circuit_declared(x: torch.Tensor, weights: torch.Tensor, depth: int = 2) -> torch.Tensor:
    t = _tables(x.shape[1])
    n = t.n
    if weights.numel() != n_weights_declared(n, depth):
        raise ValueError(f"expected {n_weights_declared(n, depth)} weights, got {weights.numel()}")
    weights = weights.to(RDTYPE)
    per_block = n * (n - 1)
    unitary = _identity(t)
    index = 0
    for layer in range(depth):
        unitary = _pair_block(unitary, weights[index : index + per_block], t)
        index += per_block
        if layer < depth - 1:
            for wire in range(n):
                unitary = _rx(unitary, weights[index + wire], wire, t)
            index += n
    return _readout(_embed_rz(x, t), unitary, t)


def circuit_mari(x: torch.Tensor, weights: torch.Tensor, depth: int = 6) -> torch.Tensor:
    t = _tables(x.shape[1])
    n = t.n
    if weights.numel() != n_weights_mari(n, depth):
        raise ValueError(f"expected {n_weights_mari(n, depth)} weights, got {weights.numel()}")
    layers = weights.to(RDTYPE).reshape(depth, n)
    unitary = _identity(t)
    for layer in range(depth):
        for i in range(0, n - 1, 2):
            unitary = _cnot(unitary, i, i + 1, t)
        for i in range(1, n - 1, 2):
            unitary = _cnot(unitary, i, i + 1, t)
        for wire in range(n):
            unitary = _ry(unitary, layers[layer, wire], wire, t)
    return _readout(_embed_ry(x, t), unitary, t)
