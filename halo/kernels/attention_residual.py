"""Triton kernels for Inkling 2's attention residuals: learned queries attend over the weightless-RMS-normed block states
and the partial block, all in fp32, without materializing the fp32 ``[rows, blocks, hidden]`` stack. One program per
row, no atomics; the block count and hidden size are runtime arguments, so one compile per padded block count, padded
query count and input dtypes serves every row count."""

from __future__ import annotations

import itertools

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# The elements of one program's ``[blocks, queries, columns]`` product tile.
_TILE_ELEMENTS = 8192
_MIN_BLOCK = 32
_MAX_BLOCK = 512


def _layout(blocks: int, queries: int) -> tuple[int, int, int]:
    """Padded block count (the partial block included), padded query count and column tile."""
    k_pad = triton.next_power_of_2(blocks + 1)
    q_pad = triton.next_power_of_2(queries)
    block = max(_MIN_BLOCK, min(_MAX_BLOCK, _TILE_ELEMENTS // (k_pad * q_pad)))
    return k_pad, q_pad, block


@triton.jit
def _load_states(block_ptr, partial_ptr, row, blocks, hidden, cols, K_PAD: tl.constexpr):
    """The row's ``[K_PAD, BLOCK]`` fp32 tile: block states in rows ``< blocks``, the partial block in row ``blocks``."""
    lane = tl.arange(0, K_PAD)
    in_col = cols < hidden
    from_blocks = tl.load(
        block_ptr + row * blocks * hidden + lane[:, None] * hidden + cols[None, :],
        mask=(lane < blocks)[:, None] & in_col[None, :],
        other=0.0,
    ).to(tl.float32)
    partial = tl.load(partial_ptr + row * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
    return tl.where((lane == blocks)[:, None], partial[None, :], from_blocks)


@triton.jit
def _load_rows(ptr, base, count, hidden, cols, PAD: tl.constexpr):
    lane = tl.arange(0, PAD)
    return tl.load(
        ptr + base + lane[:, None] * hidden + cols[None, :],
        mask=(lane < count)[:, None] & (cols < hidden)[None, :],
        other=0.0,
    ).to(tl.float32)


@triton.jit
def _weights(squares, dots, blocks, hidden, eps, scale, K_PAD: tl.constexpr):
    """Per block its rstd, and the ``[K_PAD, Q_PAD]`` logits and softmax weights over the blocks."""
    rstd = tl.rsqrt(squares / hidden + eps)
    logits = dots * rstd[:, None] * scale
    valid = tl.arange(0, K_PAD) <= blocks
    masked = tl.where(valid[:, None], logits, float("-inf"))
    exps = tl.exp(masked - tl.max(masked, axis=0)[None, :])
    return rstd, logits, exps / tl.sum(exps, axis=0)[None, :]


@triton.jit
def _fwd_kernel(
    block_ptr, partial_ptr, query_ptr, out_ptr, blocks, queries, hidden, eps, scale,
    K_PAD: tl.constexpr, Q_PAD: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    squares = tl.zeros((K_PAD,), dtype=tl.float32)
    dots = tl.zeros((K_PAD, Q_PAD), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = _load_states(block_ptr, partial_ptr, row, blocks, hidden, cols, K_PAD)
        q = _load_rows(query_ptr, 0, queries, hidden, cols, Q_PAD)
        squares += tl.sum(x * x, axis=1)
        dots += tl.sum(x[:, None, :] * q[None, :, :], axis=2)
    rstd, _, weights = _weights(squares, dots, blocks, hidden, eps, scale, K_PAD)
    coefficients = weights * rstd[:, None]
    lane = tl.arange(0, Q_PAD)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = _load_states(block_ptr, partial_ptr, row, blocks, hidden, cols, K_PAD)
        out = tl.sum(coefficients[:, :, None] * x[:, None, :], axis=0)
        tl.store(
            out_ptr + row * queries * hidden + lane[:, None] * hidden + cols[None, :],
            out,
            mask=(lane < queries)[:, None] & (cols < hidden)[None, :],
        )


@triton.jit
def _bwd_kernel(
    grad_ptr, block_ptr, partial_ptr, query_ptr, dblock_ptr, dpartial_ptr, dquery_coef_ptr,
    blocks, queries, hidden, eps, scale,
    K_PAD: tl.constexpr, Q_PAD: tl.constexpr, BLOCK: tl.constexpr, QUERY_GRAD: tl.constexpr,
):  # fmt: skip
    # With s = rstd * x and out_q = sum_j w_jq s_j, w = softmax_j(scale * Q_q . s_j):
    # dw_jq = g_q . s_j, dl = w * (dw - sum_j w dw), dS_j = sum_q w_jq g_q + scale * sum_q dl_jq Q_q and
    # dx_j = rstd_j * dS_j - rstd_j^2 * x_j * mean(dS_j * s_j), that mean being sum_q (w dw + dl * l)_jq / hidden.
    row = tl.program_id(0).to(tl.int64)
    grad_base = row * queries * hidden
    squares = tl.zeros((K_PAD,), dtype=tl.float32)
    dots = tl.zeros((K_PAD, Q_PAD), dtype=tl.float32)
    grad_dots = tl.zeros((K_PAD, Q_PAD), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = _load_states(block_ptr, partial_ptr, row, blocks, hidden, cols, K_PAD)
        q = _load_rows(query_ptr, 0, queries, hidden, cols, Q_PAD)
        g = _load_rows(grad_ptr, grad_base, queries, hidden, cols, Q_PAD)
        squares += tl.sum(x * x, axis=1)
        dots += tl.sum(x[:, None, :] * q[None, :, :], axis=2)
        grad_dots += tl.sum(x[:, None, :] * g[None, :, :], axis=2)
    rstd, logits, weights = _weights(squares, dots, blocks, hidden, eps, scale, K_PAD)
    dweights = grad_dots * rstd[:, None]
    dlogits = weights * (dweights - tl.sum(weights * dweights, axis=0)[None, :])
    projection = tl.sum(weights * dweights + dlogits * logits, axis=1) / hidden
    lane = tl.arange(0, K_PAD)
    q_lane = tl.arange(0, Q_PAD)
    if QUERY_GRAD:
        tl.store(
            dquery_coef_ptr + row * K_PAD * Q_PAD + lane[:, None] * Q_PAD + q_lane[None, :],
            dlogits * rstd[:, None] * scale,
        )
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = _load_states(block_ptr, partial_ptr, row, blocks, hidden, cols, K_PAD)
        # One query at a time as 2-D tiles: the [K_PAD, Q_PAD, BLOCK] reduction over queries miscompiles at K_PAD 16.
        dstates = tl.zeros((K_PAD, BLOCK), dtype=tl.float32)
        for index in tl.static_range(Q_PAD):
            picked = (q_lane == index)[None, :]
            query_mask = in_col & (index < queries)
            g = tl.load(grad_ptr + grad_base + index * hidden + cols, mask=query_mask, other=0.0).to(tl.float32)
            q = tl.load(query_ptr + index * hidden + cols, mask=query_mask, other=0.0).to(tl.float32)
            weight = tl.sum(tl.where(picked, weights, 0.0), axis=1)
            dlogit = tl.sum(tl.where(picked, dlogits, 0.0), axis=1)
            dstates += weight[:, None] * g[None, :] + scale * dlogit[:, None] * q[None, :]
        dx = rstd[:, None] * dstates - (rstd * rstd * projection)[:, None] * x
        tl.store(
            dblock_ptr + row * blocks * hidden + lane[:, None] * hidden + cols[None, :],
            dx.to(dblock_ptr.dtype.element_ty),
            mask=(lane < blocks)[:, None] & in_col[None, :],
        )
        partial_dx = tl.sum(tl.where((lane == blocks)[:, None], dx, 0.0), axis=0)
        tl.store(dpartial_ptr + row * hidden + cols, partial_dx.to(dpartial_ptr.dtype.element_ty), mask=in_col)


class _AttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, block_states: torch.Tensor, partial: torch.Tensor, query: torch.Tensor, eps: float
    ) -> torch.Tensor:
        hidden = partial.shape[-1]
        blocks, queries = block_states.shape[-2], query.shape[0]
        block_states, partial, query = block_states.contiguous(), partial.contiguous(), query.contiguous()
        rows = partial.numel() // hidden
        out = torch.empty(*partial.shape[:-1], queries, hidden, device=partial.device, dtype=torch.float32)
        k_pad, q_pad, block = _layout(blocks, queries)
        if rows:
            _fwd_kernel[(rows,)](
                block_states, partial, query, out, blocks, queries, hidden, eps, hidden**-0.5,
                K_PAD=k_pad, Q_PAD=q_pad, BLOCK=block,
            )  # fmt: skip
        ctx.save_for_backward(block_states, partial, query)
        ctx.eps = eps
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        block_states, partial, query = ctx.saved_tensors
        hidden = partial.shape[-1]
        blocks, queries = block_states.shape[-2], query.shape[0]
        rows = partial.numel() // hidden
        k_pad, q_pad, block = _layout(blocks, queries)
        query_grad = ctx.needs_input_grad[2]
        dblock, dpartial = torch.empty_like(block_states), torch.empty_like(partial)
        coefficients = torch.empty(
            (rows, k_pad, q_pad) if query_grad else (1,), device=partial.device, dtype=torch.float32
        )
        if rows:
            _bwd_kernel[(rows,)](
                grad_out.float().contiguous(), block_states, partial, query, dblock, dpartial, coefficients,
                blocks, queries, hidden, ctx.eps, hidden**-0.5,
                K_PAD=k_pad, Q_PAD=q_pad, BLOCK=block, QUERY_GRAD=query_grad,
            )  # fmt: skip
        dquery = None
        if query_grad:
            dquery = _query_grad(coefficients, block_states, partial, query, ctx.eps)
        return dblock, dpartial, dquery, None


def _query_grad(
    coefficients: torch.Tensor, block_states: torch.Tensor, partial: torch.Tensor, query: torch.Tensor, eps: float
) -> torch.Tensor:
    """``sum_rows sum_j c_jq x_j`` for the kernel's ``c = scale * rstd_j * dlogits_jq``, in fp32 over the raw states."""
    hidden, blocks, queries = partial.shape[-1], block_states.shape[-2], query.shape[0]
    rows = partial.numel() // hidden
    dquery = coefficients[:, blocks, :queries].t() @ partial.reshape(rows, hidden).float()
    if blocks:
        flat = coefficients[:, :blocks, :queries].reshape(rows * blocks, queries)
        dquery += flat.t() @ block_states.reshape(rows * blocks, hidden).float()
    return dquery.to(query.dtype)


def attention_residual(
    block_states: torch.Tensor, partial: torch.Tensor, query: torch.Tensor, eps: float
) -> torch.Tensor:
    """``softmax_j(Q . s_j / sqrt(hidden)) @ s`` for ``s`` the weightless RMS norm (``eps``) of ``[..., blocks, hidden]``
    ``block_states`` with ``[..., hidden]`` ``partial`` appended, against a ``[queries, hidden]`` ``query``; returns
    ``[..., queries, hidden]`` fp32. Every input gradient comes back in its input's dtype."""
    return _AttentionResidual.apply(block_states, partial, query, eps)


def warm_attention_residual_kernels(
    device: torch.device,
    state_dtypes: tuple[torch.dtype, ...],
    query_counts: tuple[int, ...],
    max_blocks: int,
    hidden: int,
    eps: float,
) -> None:
    """Compile the forward and backward for every padded block count up to ``max_blocks`` finished blocks, each query
    count, each pair of block and partial dtypes from ``state_dtypes``, and a trained and a frozen query: PEFT freezes
    the queries after the load-time warm-up. Rank-local."""
    block_counts = sorted({triton.next_power_of_2(n + 1) - 1 for n in range(max_blocks + 1)})
    for queries, query_grad in itertools.product(query_counts, (False, True)):
        query = torch.zeros(queries, hidden, device=device, dtype=torch.float32, requires_grad=query_grad)
        for blocks in block_counts:
            for block_dtype in state_dtypes:
                for partial_dtype in state_dtypes:
                    states = torch.zeros(1, blocks, hidden, device=device, dtype=block_dtype, requires_grad=True)
                    partial = torch.zeros(1, hidden, device=device, dtype=partial_dtype, requires_grad=True)
                    out = attention_residual(states, partial, query, eps)
                    inputs = (states, partial, query) if query_grad else (states, partial)
                    torch.autograd.grad(out, inputs, torch.ones_like(out))
