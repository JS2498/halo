#!/usr/bin/env python
"""Inkling 2's attention-residual kernels against an fp64 copy of the eager residual, forward and backward, for the
block residual at one and three queries and Mini's message residual, then a tiny Inkling-2-Mini with the kernels on
and off, plain and under reentrant checkpointing, and the kernels' compile count after the warm-up."""

import contextlib
import copy
import itertools
import os
from types import SimpleNamespace
from unittest import mock

import torch
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopBlockAttentionResidual,
    Inkling2LoopForCausalLM,
    Inkling2LoopMessageAttentionResidual,
)

from halo.kernels import attention_residual as kernels
from halo.kernels.attention_residual import warm_attention_residual_kernels
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import apply_inkling2_patches, warm_attention_residuals
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.numerics import fro_rel_err

KNOB = "HALO_ATTENTION_RESIDUAL_KERNELS"
EPS = 1e-6
# A kernel output or gradient holds under this or ``STOCK_ERROR_RATIO`` times what the eager residual loses at the same
# dtypes against fp64, whichever is larger; a bf16 input's gradient is rounded to bf16 on both paths.
FLOORS = {torch.float32: 1e-5, torch.bfloat16: 4e-3}
STOCK_ERROR_RATIO = 1.5
# What a wrongly computed residual must miss the same bound by.
CONTROL_MARGIN = 10.0
# Widths on and off the column tile, and Mini's; block counts from none to Inkling-2-Small's eight.
HIDDEN_SIZES = (64, 300, 2304)
BLOCK_COUNTS = (0, 1, 3, 4, 8)
# Block-state and partial-block dtypes: a sublayer's attention input, its MLP input, and an fp32 run.
STATE_DTYPES = ((torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32), (torch.float32, torch.float32))
ROW_SHAPES = ((1, 1), (2, 19), (1, 130))
MODEL_FP32_TOL = 1e-4
_KERNEL_FUNCTIONS = (kernels._fwd_kernel, kernels._bwd_kernel)
# The residuals a decoder runs: an attention or MLP input, a full-attention layer's q/k/v input, Mini's messages.
KINDS = ("block1", "block3", "message")


@contextlib.contextmanager
def knob(value: str):
    """The knob at ``value``; with it on, the block must reach the kernel at least once, and with it off never."""
    previous = os.environ.get(KNOB)
    os.environ[KNOB] = value
    try:
        with mock.patch.object(family, "attention_residual", wraps=family.attention_residual) as kernel:
            yield
        assert kernel.called == (value == "1"), f"knob {value}: the kernel ran {kernel.call_count} times"
    finally:
        if previous is None:
            os.environ.pop(KNOB)
        else:
            os.environ[KNOB] = previous


def _module(kind: str, hidden: int) -> torch.nn.Module:
    apply_inkling2_patches()
    config = SimpleNamespace(
        hidden_size=hidden, _attn_implementation="eager", loop_layer_index_start=2, loop_layer_index_end=6
    )
    torch.manual_seed(hidden)
    if kind == "message":
        module = Inkling2LoopMessageAttentionResidual(config)
    else:
        module = Inkling2LoopBlockAttentionResidual(config, num_queries=int(kind[-1]))
    torch.nn.init.normal_(module.query, std=1.0)
    return module.cuda()


def _call(module: torch.nn.Module, block_states: torch.Tensor, partial: torch.Tensor) -> torch.Tensor:
    if isinstance(module, Inkling2LoopMessageAttentionResidual):
        return module(block_states, partial, 1)
    return torch.stack(module(block_states, partial), dim=-2)


def _inputs(rows, blocks, hidden, dtypes):
    generator = torch.Generator(device="cuda").manual_seed(blocks * hidden + rows[-1])
    block_states = torch.randn(*rows, blocks, hidden, generator=generator, device="cuda") * 3
    partial = torch.randn(*rows, hidden, generator=generator, device="cuda") * 3
    partial[0, 0] = 0  # An all-zero state, as a padded position's.
    return block_states.to(dtypes[0]), partial.to(dtypes[1])


def _vjp(module, block_states, partial, mode, *, query_scale=1.0):
    """Output and the gradients of the states and the query for one fixed cotangent."""
    module = copy.deepcopy(module)
    with torch.no_grad():
        module.query.mul_(query_scale)
    module.zero_grad()
    block_states = block_states.detach().clone().requires_grad_()
    partial = partial.detach().clone().requires_grad_()
    with knob(mode):
        out = _call(module, block_states, partial)
    cotangent = torch.randn(out.shape, generator=torch.Generator(device="cuda").manual_seed(1), device="cuda")
    out.backward(cotangent.to(out.dtype))
    grads = [block_states.grad, partial.grad]
    if module.query.requires_grad:
        grads.append(module.query.grad)
    return [out.detach(), *grads]


def _worst(candidate, reference) -> float:
    assert len(candidate) == len(reference)
    return max(fro_rel_err(got, want) for got, want in zip(candidate, reference, strict=True) if want.norm() > 0)


def _case(kind, hidden, blocks, rows, dtypes, trained=True):
    module = _module(kind, hidden).requires_grad_(trained)
    block_states, partial = _inputs(rows, blocks, hidden, dtypes)
    reference = _vjp(copy.deepcopy(module).double(), block_states.double(), partial.double(), "0")
    stock = _vjp(module, block_states, partial, "0")
    return module, block_states, partial, reference, _worst(stock, reference)


def _bound(dtypes, stock: float) -> float:
    floor = FLOORS[torch.bfloat16 if torch.bfloat16 in dtypes else torch.float32]
    return max(floor, STOCK_ERROR_RATIO * stock)


def test_kernels_match_fp64_no_worse_than_eager(dtypes):
    for kind in KINDS:
        for hidden in HIDDEN_SIZES:
            for blocks in BLOCK_COUNTS:
                for rows in ROW_SHAPES:
                    module, block_states, partial, reference, stock = _case(kind, hidden, blocks, rows, dtypes)
                    fused = _worst(_vjp(module, block_states, partial, "1"), reference)
                    bound = _bound(dtypes, stock)
                    assert fused <= bound, f"{kind} hidden={hidden} blocks={blocks} rows={rows}: {fused} > {bound}"


def test_a_frozen_query_gets_no_gradient_and_the_same_state_gradients():
    dtypes = (torch.bfloat16, torch.float32)
    for kind in KINDS:
        trained = _vjp(_module(kind, 300), *_inputs((2, 19), 3, 300, dtypes), "1")
        frozen = _vjp(_module(kind, 300).requires_grad_(False), *_inputs((2, 19), 3, 300, dtypes), "1")
        assert len(frozen) == 3, f"{kind}: a frozen query returned a gradient"
        for got, want in zip(frozen, trained[:3], strict=True):
            assert torch.equal(got, want), f"{kind}: the state gradients depend on whether the query trains"


def test_negative_controls_fail_the_comparison():
    """A query off by 10% and an eps of 1 (the states' mean square is about 9) each miss the bound the kernel meets."""
    dtypes = (torch.bfloat16, torch.float32)
    module, block_states, partial, reference, stock = _case("block3", 300, 3, (2, 19), dtypes)
    bound = _bound(dtypes, stock)
    shifted = _worst(_vjp(module, block_states, partial, "1", query_scale=1.1), reference)
    assert shifted > CONTROL_MARGIN * bound, f"a 10% query shift stays within {shifted} of the bound {bound}"
    module.norm.eps = 1.0
    loose = _worst(_vjp(module, block_states, partial, "1"), reference)
    assert loose > CONTROL_MARGIN * bound, f"a wrong eps stays within {loose} of the bound {bound}"


def test_runs_repeat_bitwise():
    module, block_states, partial, _, _ = _case("message", 2304, 4, (1, 130), (torch.bfloat16, torch.float32))
    first = _vjp(module, block_states, partial, "1")
    second = _vjp(module, block_states, partial, "1")
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def _clear_kernel_caches() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()


# Triton specializes an integer argument on divisibility by 16 and on 1, so 16 and 4096 rows are in beside odd counts.
ROW_COUNTS = ((1, 1), (1, 16), (1, 37), (3, 513), (1, 4096))


def test_no_compile_after_the_warm_up_for_any_row_or_block_count():
    _clear_kernel_caches()
    warm_attention_residual_kernels(
        torch.device("cuda"), (torch.bfloat16, torch.float32), (1, 3, 4), max(BLOCK_COUNTS), 2304, EPS
    )
    warm = _compiled_binaries()
    assert warm > 0, "the warm-up compiled nothing"
    for kind, trained in itertools.product(KINDS, (True, False)):
        module = _module(kind, 2304).requires_grad_(trained)
        for blocks in range(max(BLOCK_COUNTS) + 1):
            for rows in ROW_COUNTS:
                _vjp(module, *_inputs(rows, blocks, 2304, (torch.bfloat16, torch.float32)), "1")
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after the warm-up"
    for fn in _KERNEL_FUNCTIONS:
        sizes = [p for p, name in zip(fn.params, fn.arg_names, strict=True) if name in ("hidden", "blocks")]
        assert sizes and not any(p.is_constexpr for p in sizes), f"{fn.__name__} compiles per size"


def test_a_removed_warm_up_is_caught_by_the_count():
    """Negative control: with no warm-up the first call compiles, so the count above would fail."""
    _clear_kernel_caches()
    _vjp(_module("block1", 2304), *_inputs((1, 37), 3, 2304, (torch.bfloat16, torch.float32)), "1")
    compiled = _compiled_binaries()
    assert compiled > 0, (
        f"no binary counted after a cold call; caches hold {[len(fn.device_caches) for fn in _KERNEL_FUNCTIONS]}"
    )


def _tiny_mini() -> torch.nn.Module:
    apply_inkling2_patches()
    config = Inkling2LoopTextConfig(**{**TINY_INKLING2_LOOP_TEXT, "unpadded_vocab_size": 512})
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = Inkling2LoopForCausalLM(config).cuda().float()
    excite_messages(model)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(("attention_input.query", "mlp_input.query", "final_input.query")):
                param.normal_(std=0.5)
    return model


def _loss_and_grads(model, input_ids, mode, checkpointing):
    model = copy.deepcopy(model).train()
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    with knob(mode):
        loss = model(input_ids=input_ids, labels=input_ids).loss
    loss.backward()
    return loss.detach(), {name: p.grad for name, p in model.named_parameters() if p.grad is not None}


def test_tiny_mini_matches_with_the_kernels_off(checkpointing):
    model = _tiny_mini()
    input_ids = torch.randint(0, 512, (2, 48), generator=torch.Generator().manual_seed(2)).cuda()
    off_loss, off_grads = _loss_and_grads(model, input_ids, "0", checkpointing)
    on_loss, on_grads = _loss_and_grads(model, input_ids, "1", checkpointing)
    assert on_grads.keys() == off_grads.keys()
    assert fro_rel_err(on_loss, off_loss) <= MODEL_FP32_TOL, f"loss {on_loss.item()} vs {off_loss.item()}"
    queries = [name for name in off_grads if name.endswith(".query")]
    assert queries, "no residual query received a gradient"
    for name, grad in off_grads.items():
        if grad.norm() > 0:
            err = fro_rel_err(on_grads[name], grad)
            assert err <= MODEL_FP32_TOL, f"{name}: relative error {err}"


def test_the_model_warm_up_covers_a_step(freeze_queries):
    """``freeze_queries`` freezes them after the warm-up, as PEFT does after the load."""
    model = _tiny_mini()
    _clear_kernel_caches()
    warm_attention_residuals(model)
    if freeze_queries:
        for name, param in model.named_parameters():
            if name.endswith(".query"):
                param.requires_grad_(False)
    warm = _compiled_binaries()
    assert warm > 0, "the model warm-up compiled nothing"
    input_ids = torch.randint(0, 512, (1, 37), generator=torch.Generator().manual_seed(3)).cuda()
    _loss_and_grads(model, input_ids, "1", checkpointing=True)
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled in the step"


@gpu_test_main(exact_world_size=1, prefix="attention_residual_kernels", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtypes in STATE_DTYPES:
        name = "/".join(str(dtype).removeprefix("torch.") for dtype in dtypes)
        record_check(checks, f"matches_fp64[{name}]", lambda: test_kernels_match_fp64_no_worse_than_eager(dtypes))
    record_check(checks, "frozen_query", test_a_frozen_query_gets_no_gradient_and_the_same_state_gradients)
    record_check(checks, "negative_controls", test_negative_controls_fail_the_comparison)
    record_check(checks, "repeatable", test_runs_repeat_bitwise)
    record_check(checks, "no_compile_after_warm_up", test_no_compile_after_the_warm_up_for_any_row_or_block_count)
    record_check(checks, "no_warm_up_compiles_in_a_step", test_a_removed_warm_up_is_caught_by_the_count)
    for checkpointing in (False, True):
        record_check(
            checks,
            f"tiny_mini[checkpointing={checkpointing}]",
            lambda: test_tiny_mini_matches_with_the_kernels_off(checkpointing),
        )
    for freeze_queries in (False, True):
        record_check(
            checks,
            f"model_warm_up[freeze_queries={freeze_queries}]",
            lambda: test_the_model_warm_up_covers_a_step(freeze_queries),
        )
    return {"checks": checks}


if __name__ == "__main__":
    run()
