"""The circuits: agreement with PennyLane, and the structural facts stated in AUDIT.md."""

import numpy as np
import pytest
import torch

from qsnn import circuits

N = 5


def _random_inputs(batch, n_weights, seed):
    rng = np.random.default_rng(seed)
    x = torch.tensor(rng.uniform(-np.pi / 2, np.pi / 2, (batch, N)))
    w = torch.tensor(rng.uniform(-np.pi, np.pi, n_weights))
    return x, w


# --- structural facts about the circuit as the 2023 notebooks code it --------------------

def test_2023_circuit_reads_20_of_the_45_declared_weights():
    x, w = _random_inputs(8, circuits.n_weights_declared(N, 2), seed=0)
    w.requires_grad_(True)
    circuits.circuit_2023(x, w).sum().backward()
    used = (w.grad.abs() > 0).nonzero().flatten().tolist()
    assert circuits.n_weights_2023(N) == 20
    assert max(used) < 20                       # weights 20..44 never enter the circuit
    assert torch.all(w.grad[20:] == 0)


def test_2023_circuit_readout_on_qubit_0_is_identically_zero():
    x, w = _random_inputs(2000, 45, seed=1)
    out = circuits.circuit_2023(x, w)
    assert out[:, 0].abs().max() < 1e-12
    assert out[:, 1:].abs().max() > 0.5         # the other four readouts are live


def test_2023_circuit_ignores_input_feature_0():
    x, w = _random_inputs(64, 45, seed=2)
    x.requires_grad_(True)
    jacobian_column = torch.autograd.grad(circuits.circuit_2023(x, w).abs().sum(), x)[0]
    assert jacobian_column[:, 0].abs().max() < 1e-12
    assert jacobian_column[:, 1:].abs().max() > 1e-3

    shifted = x.detach().clone()
    shifted[:, 0] += 1.234
    assert torch.allclose(circuits.circuit_2023(x.detach(), w), circuits.circuit_2023(shifted, w), atol=1e-12)


def test_2023_circuit_readout_k_depends_only_on_inputs_1_to_k():
    x, w = _random_inputs(64, 45, seed=5)
    x.requires_grad_(True)
    out = circuits.circuit_2023(x, w)
    for readout in range(N - 1):
        gradient = torch.autograd.grad(out[:, readout].sum(), x, retain_graph=True)[0]
        assert gradient[:, readout + 1:].abs().max() < 1e-12


def test_2023_circuit_readouts_are_near_zero_at_the_notebooks_initialisation():
    rng = np.random.default_rng(6)
    x = torch.tensor(rng.uniform(-np.pi / 2, np.pi / 2, (2000, N)))
    for _ in range(20):
        w = torch.tensor(0.01 * rng.standard_normal(45))        # q_delta = 0.01
        assert circuits.circuit_2023(x, w).abs().max() < 0.1


# --- the reconstruction and the reference circuit have no dead parts ----------------------

@pytest.mark.parametrize("circuit, n_weights", [
    (circuits.circuit_declared, circuits.n_weights_declared(N, 2)),
    (circuits.circuit_mari, circuits.n_weights_mari(N, 6)),
])
def test_every_readout_input_and_weight_is_live(circuit, n_weights):
    x, w = _random_inputs(256, n_weights, seed=3)
    x.requires_grad_(True)
    w.requires_grad_(True)
    out = circuit(x, w)
    assert out.abs().amax(dim=0).min() > 0.3                    # every readout varies
    for readout in range(N):
        gx, gw = torch.autograd.grad(out[:, readout].sum(), (x, w), retain_graph=True)
        assert gw.abs().max() > 1e-3
    gx, gw = torch.autograd.grad((out * torch.arange(1, N + 1)).sum(), (x, w))
    assert (gx.abs().amax(dim=0) > 1e-3).all()                  # every input feature matters
    assert (gw.abs() > 1e-6).all()                              # every weight matters


def test_declared_weight_count_matches_the_notebooks():
    # pre-training notebooks: n(n-1)*depth + n ; test-bench notebooks: n(n-1)*depth + n*(depth-1)
    assert circuits.n_weights_declared(N, 2) == N * (N - 1) * 2 + N == 45


# --- agreement with PennyLane ---------------------------------------------------------------

qml = pytest.importorskip("pennylane")


def _pennylane_2023(x, w):
    """The notebooks' ``quantum_net`` verbatim (H_layer, RZ_layer, entangling_layer)."""
    dev = qml.device("default.qubit", wires=N)

    def entangling_layer(nqubits, weights):
        weights_ = (weight for weight in weights)
        for i in range(1, nqubits):
            for j in range(i):
                qml.CNOT(wires=[j, i])
                qml.RZ(next(weights_), wires=i)
                qml.RX(next(weights_), wires=i)
                qml.CNOT(wires=[j, i])

    @qml.qnode(dev)
    def node(features, weights):
        for idx in range(N):
            qml.Hadamard(wires=idx)
        for idx, element in enumerate(features):
            qml.RZ(element, wires=idx)
        entangling_layer(N, weights)
        return [qml.expval(qml.PauliZ(position)) for position in range(N)]

    return np.array([node(row, w) for row in x], dtype=float)


def _pennylane_declared(x, w, depth=2):
    dev = qml.device("default.qubit", wires=N)

    @qml.qnode(dev)
    def node(features, weights):
        for idx in range(N):
            qml.Hadamard(wires=idx)
        for idx, element in enumerate(features):
            qml.RZ(element, wires=idx)
        k = 0
        for layer in range(depth):
            for i in range(1, N):
                for j in range(i):
                    qml.CNOT(wires=[j, i])
                    qml.RZ(weights[k], wires=i)
                    qml.RX(weights[k + 1], wires=i)
                    qml.CNOT(wires=[j, i])
                    k += 2
            if layer < depth - 1:
                for idx in range(N):
                    qml.RX(weights[k + idx], wires=idx)
                k += N
        return [qml.expval(qml.PauliZ(position)) for position in range(N)]

    return np.array([node(row, w) for row in x], dtype=float)


def _pennylane_mari(x, w, depth=6):
    """``quantum_net`` of the PennyLane transfer-learning demo (Mari et al.), on N qubits."""
    dev = qml.device("default.qubit", wires=N)

    @qml.qnode(dev)
    def node(features, weights):
        for idx in range(N):
            qml.Hadamard(wires=idx)
        for idx, element in enumerate(features):
            qml.RY(element, wires=idx)
        for k in range(depth):
            for i in range(0, N - 1, 2):
                qml.CNOT(wires=[i, i + 1])
            for i in range(1, N - 1, 2):
                qml.CNOT(wires=[i, i + 1])
            for idx in range(N):
                qml.RY(weights[k * N + idx], wires=idx)
        return [qml.expval(qml.PauliZ(position)) for position in range(N)]

    return np.array([node(row, w) for row in x], dtype=float)


@pytest.mark.parametrize("ours, reference, n_weights", [
    (circuits.circuit_2023, _pennylane_2023, 45),
    (circuits.circuit_declared, _pennylane_declared, 45),
    (circuits.circuit_mari, _pennylane_mari, 30),
])
def test_matches_pennylane(ours, reference, n_weights):
    x, w = _random_inputs(12, n_weights, seed=4)
    expected = reference(x.numpy(), w.numpy())
    assert np.allclose(ours(x, w).numpy(), expected, atol=1e-10)
