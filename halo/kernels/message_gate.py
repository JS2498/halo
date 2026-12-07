"""Triton kernels for Inkling-2-Mini's message gate on either side of its three projections: the gate input (the
weightless RMS norms of the hidden states and the message, concatenated and cast to the down projection's dtype) and
the combine ``(1 - tanh(forget)) * hidden + tanh(gain) * message``, both in fp32 registers without an fp32 copy of a
``[rows, hidden]`` input. One program per row reads row-strided inputs; row strides are not specialized, so one compile
per input dtypes and power-of-two row tile serves every row count and layout."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

_STRIDES = ("hidden_stride", "message_stride")


def _launch(hidden: int) -> dict[str, int]:
    """The row tile and warps: a whole row per program."""
    block = triton.next_power_of_2(hidden)
    return {"BLOCK": block, "num_warps": max(1, min(16, block // 256))}


def _rows(tensor: torch.Tensor, hidden: int) -> torch.Tensor:
    """``tensor`` as ``[rows, hidden]`` with unit column stride, a view where its strides allow (a message unbound from
    the stacked four)."""
    rows = tensor.reshape(-1, hidden)
    return rows if rows.stride(-1) == 1 else rows.contiguous()


@triton.jit
def _load_row(ptr, row, stride, cols, mask):
    return tl.load(ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)


@triton.jit
def _rstd(x, hidden, eps):
    return tl.rsqrt(tl.sum(x * x, axis=0) / hidden + eps)


@triton.jit(do_not_specialize=_STRIDES)
def _inputs_fwd_kernel(
    hidden_ptr, message_ptr, out_ptr, hidden_stride, message_stride, hidden, eps, BLOCK: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden
    out = out_ptr + row * 2 * hidden + cols
    h = _load_row(hidden_ptr, row, hidden_stride, cols, mask)
    tl.store(out, (h * _rstd(h, hidden, eps)).to(out_ptr.dtype.element_ty), mask=mask)
    m = _load_row(message_ptr, row, message_stride, cols, mask)
    tl.store(out + hidden, (m * _rstd(m, hidden, eps)).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _rms_norm_grad(x, grad, hidden, eps):
    """``d(x * rstd)`` for ``rstd = (mean(x^2) + eps)^-1/2``."""
    rstd = _rstd(x, hidden, eps)
    return rstd * grad - x * (rstd * rstd * rstd * tl.sum(grad * x, axis=0) / hidden)


@triton.jit(do_not_specialize=_STRIDES)
def _inputs_bwd_kernel(
    grad_ptr, hidden_ptr, message_ptr, dhidden_ptr, dmessage_ptr, hidden_stride, message_stride, hidden, eps,
    BLOCK: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden
    grad = grad_ptr + row * 2 * hidden + cols
    h = _load_row(hidden_ptr, row, hidden_stride, cols, mask)
    dh = _rms_norm_grad(h, tl.load(grad, mask=mask, other=0.0).to(tl.float32), hidden, eps)
    tl.store(dhidden_ptr + row * hidden + cols, dh.to(dhidden_ptr.dtype.element_ty), mask=mask)
    m = _load_row(message_ptr, row, message_stride, cols, mask)
    dm = _rms_norm_grad(m, tl.load(grad + hidden, mask=mask, other=0.0).to(tl.float32), hidden, eps)
    tl.store(dmessage_ptr + row * hidden + cols, dm.to(dmessage_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=_STRIDES)
def _combine_fwd_kernel(
    forget_ptr, gain_ptr, hidden_ptr, message_ptr, out_ptr, hidden_stride, message_stride, hidden,
    BLOCK: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden
    forget = tanh(_load_row(forget_ptr, row, hidden, cols, mask))
    gain = tanh(_load_row(gain_ptr, row, hidden, cols, mask))
    h = _load_row(hidden_ptr, row, hidden_stride, cols, mask)
    m = _load_row(message_ptr, row, message_stride, cols, mask)
    tl.store(out_ptr + row * hidden + cols, (1 - forget) * h + gain * m, mask=mask)


@triton.jit(do_not_specialize=_STRIDES)
def _combine_bwd_kernel(
    grad_ptr, forget_ptr, gain_ptr, hidden_ptr, message_ptr, dforget_ptr, dgain_ptr, dhidden_ptr, dmessage_ptr,
    hidden_stride, message_stride, hidden, BLOCK: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden
    offsets = row * hidden + cols
    grad = _load_row(grad_ptr, row, hidden, cols, mask)
    forget = tanh(_load_row(forget_ptr, row, hidden, cols, mask))
    gain = tanh(_load_row(gain_ptr, row, hidden, cols, mask))
    h = _load_row(hidden_ptr, row, hidden_stride, cols, mask)
    m = _load_row(message_ptr, row, message_stride, cols, mask)
    tl.store(dforget_ptr + offsets, (-grad * h * (1 - forget * forget)).to(dforget_ptr.dtype.element_ty), mask=mask)
    tl.store(dgain_ptr + offsets, (grad * m * (1 - gain * gain)).to(dgain_ptr.dtype.element_ty), mask=mask)
    tl.store(dhidden_ptr + offsets, (grad * (1 - forget)).to(dhidden_ptr.dtype.element_ty), mask=mask)
    tl.store(dmessage_ptr + offsets, (grad * gain).to(dmessage_ptr.dtype.element_ty), mask=mask)


class _MessageGateInputs(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, hidden_states: torch.Tensor, message: torch.Tensor, eps: float, dtype: torch.dtype
    ) -> torch.Tensor:
        hidden = hidden_states.shape[-1]
        h, m = _rows(hidden_states, hidden), _rows(message, hidden)
        out = torch.empty(*hidden_states.shape[:-1], 2 * hidden, device=hidden_states.device, dtype=dtype)
        if h.shape[0]:
            _inputs_fwd_kernel[(h.shape[0],)](h, m, out, h.stride(0), m.stride(0), hidden, eps, **_launch(hidden))
        ctx.save_for_backward(h, m)
        ctx.eps, ctx.shapes = eps, (hidden_states.shape, message.shape)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        h, m = ctx.saved_tensors
        hidden = h.shape[-1]
        dh = torch.empty(h.shape, device=h.device, dtype=h.dtype)
        dm = torch.empty(m.shape, device=m.device, dtype=m.dtype)
        if h.shape[0]:
            _inputs_bwd_kernel[(h.shape[0],)](
                grad_out.contiguous(), h, m, dh, dm, h.stride(0), m.stride(0), hidden, ctx.eps, **_launch(hidden)
            )  # fmt: skip
        return dh.view(ctx.shapes[0]), dm.view(ctx.shapes[1]), None, None


class _MessageGateCombine(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, forget: torch.Tensor, gain: torch.Tensor, hidden_states: torch.Tensor, message: torch.Tensor
    ) -> torch.Tensor:
        hidden = hidden_states.shape[-1]
        f, g = forget.reshape(-1, hidden).contiguous(), gain.reshape(-1, hidden).contiguous()
        h, m = _rows(hidden_states, hidden), _rows(message, hidden)
        out = torch.empty(hidden_states.shape, device=hidden_states.device, dtype=torch.float32)
        if h.shape[0]:
            _combine_fwd_kernel[(h.shape[0],)](f, g, h, m, out, h.stride(0), m.stride(0), hidden, **_launch(hidden))
        ctx.save_for_backward(f, g, h, m)
        ctx.shapes = (forget.shape, gain.shape, hidden_states.shape, message.shape)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        f, g, h, m = ctx.saved_tensors
        hidden = h.shape[-1]
        grads = [torch.empty(t.shape, device=t.device, dtype=t.dtype) for t in (f, g, h, m)]
        if h.shape[0]:
            _combine_bwd_kernel[(h.shape[0],)](
                grad_out.float().contiguous(), f, g, h, m, *grads, h.stride(0), m.stride(0), hidden, **_launch(hidden)
            )  # fmt: skip
        return tuple(grad.view(shape) for grad, shape in zip(grads, ctx.shapes, strict=True))


def message_gate_inputs(
    hidden_states: torch.Tensor, message: torch.Tensor, eps: float, dtype: torch.dtype
) -> torch.Tensor:
    """``cat([rms_norm(hidden_states), rms_norm(message)], -1)``, both weightless at ``eps`` in fp32, cast to
    ``dtype``; ``hidden_states`` and ``message`` share a shape. Every input gradient comes back in its input's dtype."""
    return _MessageGateInputs.apply(hidden_states, message, eps, dtype)


def message_gate_combine(
    forget: torch.Tensor, gain: torch.Tensor, hidden_states: torch.Tensor, message: torch.Tensor
) -> torch.Tensor:
    """``(1 - tanh(forget)) * hidden_states + tanh(gain) * message`` in fp32 over four tensors of one shape; returns
    fp32. Every input gradient comes back in its input's dtype."""
    return _MessageGateCombine.apply(forget, gain, hidden_states, message)


def warm_message_gate_kernels(
    device: torch.device, state_dtypes: tuple[torch.dtype, ...], gate_dtypes: tuple[torch.dtype, ...], hidden: int
) -> None:
    """Compile both kernels' forward and backward for every pair of hidden-state and message dtypes from
    ``state_dtypes``, against each dtype from ``gate_dtypes`` as the gate input's and as both logits'. Rank-local."""
    for hidden_dtype in state_dtypes:
        for message_dtype in state_dtypes:
            states = torch.zeros(1, hidden, device=device, dtype=hidden_dtype, requires_grad=True)
            message = torch.zeros(1, hidden, device=device, dtype=message_dtype, requires_grad=True)
            for dtype in gate_dtypes:
                out = message_gate_inputs(states, message, 1e-6, dtype)
                torch.autograd.grad(out, (states, message), torch.ones_like(out))
                forget = torch.zeros(1, hidden, device=device, dtype=dtype, requires_grad=True)
                gain = torch.zeros(1, hidden, device=device, dtype=dtype, requires_grad=True)
                out = message_gate_combine(forget, gain, states, message)
                torch.autograd.grad(out, (forget, gain, states, message), torch.ones_like(out))
