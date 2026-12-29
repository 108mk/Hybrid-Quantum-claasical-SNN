"""The spiking layer: agreement with pytorch-spiking 0.1.0 and its basic properties."""

import pytest
import torch

from qsnn.spiking import SpikingActivation, SpikingBackbone, TemporalAvgPool


def test_output_is_an_unbiased_estimate_of_the_rate():
    layer = SpikingActivation(torch.nn.ReLU(), dt=0.01)
    rates = torch.tensor([0.5, 2.0, 7.5, 12.0])
    inputs = rates.expand(200_000, 10, 4)
    pooled = TemporalAvgPool()(layer(inputs, generator=torch.Generator().manual_seed(0)))
    assert torch.allclose(pooled.mean(0), rates, rtol=0.03)
    # with 10 steps of dt = 0.01 a neuron below rate 10 fires at most once: values are 0 or 10
    assert set(pooled[:, 0].unique().tolist()) == {0.0, 10.0}


def test_gradient_is_that_of_the_base_activation():
    layer = SpikingActivation(torch.nn.ReLU(), dt=0.01)
    inputs = torch.randn(16, 10, 8, generator=torch.Generator().manual_seed(1), requires_grad=True)
    layer(inputs).sum().backward()
    assert torch.equal(inputs.grad, (inputs > 0).float())


def test_same_generator_seed_gives_the_same_spikes():
    backbone = SpikingBackbone()
    x = torch.rand(4, 10, 784, generator=torch.Generator().manual_seed(2))
    a = backbone.features(x, generator=torch.Generator().manual_seed(3))
    b = backbone.features(x, generator=torch.Generator().manual_seed(3))
    assert torch.equal(a, b)


def test_matches_pytorch_spiking_library():
    pytorch_spiking = pytest.importorskip("pytorch_spiking")
    inputs = 30 * torch.randn(32, 10, 64, generator=torch.Generator().manual_seed(4))

    ours = SpikingActivation(torch.nn.ReLU(), dt=0.01)
    theirs = pytorch_spiking.SpikingActivation(torch.nn.ReLU(), dt=0.01, spiking_aware_training=True)

    # the library draws its initial voltage from the global generator; ours from the same stream
    torch.manual_seed(5)
    expected = theirs(inputs.clone())
    torch.manual_seed(5)
    got = ours(inputs.clone())
    assert torch.equal(got, expected)

    # and the same gradient
    a = inputs.clone().requires_grad_(True)
    b = inputs.clone().requires_grad_(True)
    theirs(a).sum().backward()
    ours(b).sum().backward()
    assert torch.equal(a.grad, b.grad)
