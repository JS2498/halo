"""Inkling 2's fused-kernel patches, the weightless norm and the experts' softcapped SwiGLU: upstream's outputs and
input gradients on Inkling 2's classes and Inkling-2-Mini's copies; ``apply_inkling2_patches`` installs them on both.
Off CUDA the SwiGLU combine runs its eager form, which must be upstream's bit for bit."""

from types import SimpleNamespace

import pytest
import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2SoftcappedSwiGLU, Inkling2UnweightedRMSNorm
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopSoftcappedSwiGLU,
    Inkling2LoopUnweightedRMSNorm,
)

from halo.models.families.inkling2 import (
    UPSTREAM_SOFTCAPPED_SWIGLU_FORWARD,
    UPSTREAM_UNWEIGHTED_RMS_NORM_FORWARD,
    _softcapped_swiglu_forward,
    _unweighted_rms_norm_forward,
    apply_inkling2_patches,
)

HIDDEN = 96


def _scored(forward, module, states):
    states.grad = None
    out = forward(module, states)
    # Weights that differ per column, so a wrong gradient direction cannot cancel out in the sum.
    (out.float() * torch.linspace(-1.0, 2.0, HIDDEN)).sum().backward()
    return out.detach(), states.grad.clone()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("norm_class", [Inkling2UnweightedRMSNorm, Inkling2LoopUnweightedRMSNorm])
def test_the_patch_is_the_upstream_norm(norm_class, dtype):
    torch.manual_seed(0)
    module = norm_class(eps=1e-6)
    # Rows of very different scale, one near zero so eps matters.
    scales = torch.tensor([1e-4, 1.0, 30.0]).view(3, 1, 1)
    states = (torch.randn(3, 5, HIDDEN) * scales).to(dtype).requires_grad_()
    expected = _scored(UPSTREAM_UNWEIGHTED_RMS_NORM_FORWARD, module, states)
    actual = _scored(_unweighted_rms_norm_forward, module, states)
    assert actual[0].dtype == dtype
    tolerance = {} if dtype == torch.bfloat16 else {"rtol": 1e-6, "atol": 1e-6}
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, **tolerance)


def test_the_patch_reads_the_module_eps():
    states = torch.full((1, HIDDEN), 1e-3)
    small, large = Inkling2UnweightedRMSNorm(eps=1e-12), Inkling2UnweightedRMSNorm(eps=1.0)
    assert (
        _unweighted_rms_norm_forward(small, states).mean() > 100 * _unweighted_rms_norm_forward(large, states).mean()
    )


def _swiglu_scored(forward, module, gate, up):
    gate.grad = up.grad = None
    out = forward(module, gate, up)
    (out.float() * torch.linspace(-1.0, 2.0, HIDDEN)).sum().backward()
    return out.detach(), gate.grad.clone(), up.grad.clone()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("swiglu_class", [Inkling2SoftcappedSwiGLU, Inkling2LoopSoftcappedSwiGLU])
def test_the_patch_is_the_upstream_swiglu(swiglu_class, dtype):
    torch.manual_seed(0)
    # An up cap of 2 so both softcaps bend on these inputs.
    module = swiglu_class(SimpleNamespace(mlp_gate_softcap=4.0, mlp_up_softcap=2.0))
    gate = (torch.randn(4, 3, HIDDEN) * 6).to(dtype).requires_grad_()
    up = (torch.randn(4, 3, HIDDEN) * 6).to(dtype).requires_grad_()
    expected = _swiglu_scored(UPSTREAM_SOFTCAPPED_SWIGLU_FORWARD, module, gate, up)
    actual = _swiglu_scored(_softcapped_swiglu_forward, module, gate, up)
    assert actual[0].dtype == dtype
    for got, want in zip(actual, expected, strict=True):
        assert torch.equal(got, want)


def test_apply_installs_the_patches():
    apply_inkling2_patches()
    for norm in (Inkling2UnweightedRMSNorm, Inkling2LoopUnweightedRMSNorm):
        assert norm.forward is _unweighted_rms_norm_forward
    for swiglu in (Inkling2SoftcappedSwiGLU, Inkling2LoopSoftcappedSwiGLU):
        assert swiglu.forward is _softcapped_swiglu_forward


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
