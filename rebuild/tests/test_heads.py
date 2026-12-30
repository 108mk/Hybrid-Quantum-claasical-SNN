"""How many parameters of each head can change its output."""

import pytest
import torch

from qsnn import heads


def _live_parameters(head: torch.nn.Module) -> int:
    torch.manual_seed(0)
    with torch.no_grad():                      # leave the near-zero initial circuit weights
        for parameter in head.parameters():
            parameter.copy_(torch.randn_like(parameter))
    parameters = list(head.parameters())
    live = [torch.zeros_like(p, dtype=torch.bool) for p in parameters]
    for _ in range(4):
        out = head(torch.randn(64, 128))
        for k in range(out.shape[1]):
            target = (out[:, k] * torch.randn(64)).sum()
            for mask, grad in zip(live, torch.autograd.grad(target, parameters, retain_graph=True)):
                mask |= grad.abs() > 1e-12
    return sum(int(mask.sum()) for mask in live)


@pytest.mark.parametrize("name", list(heads.HEADS))
def test_parameters_that_can_change_the_output(name):
    assert _live_parameters(heads.build_head(name)) == heads.HEADS[name][1]


def test_2023_head_allocates_720_parameters_and_561_are_live():
    head = heads.build_head("quantum_2023")
    assert sum(p.numel() for p in head.parameters()) == 720
    assert _live_parameters(head) == 561
