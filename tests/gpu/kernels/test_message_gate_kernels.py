#!/usr/bin/env python
"""Inkling-2-Mini's message-gate kernels against an fp64 copy of the unfused gate, forward and backward, at the run's
fp32 states and at bf16 ones, with fp32 and bf16 projections and row-strided messages; then a tiny Inkling-2-Mini with
the kernels on and off, plain and under reentrant checkpointing, and the kernels' compile count after the warm-up."""

import contextlib
import copy
import os
from types import SimpleNamespace
from unittest import mock

import torch
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM, Inkling2LoopMessageGate

from halo.kernels import message_gate as kernels
from halo.kernels.message_gate import warm_message_gate_kernels
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import apply_inkling2_patches, warm_message_gates
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.numerics import fro_rel_err

KNOB = "HALO_MESSAGE_GATE_KERNELS"
EPS = 1e-6
RANK = 64
# A kernel output or gradient holds under this or ``STOCK_ERROR_RATIO`` times what the unfused gate loses at the same
# dtypes against fp64, whichever is larger.
FLOORS = {torch.float32: 1e-5, torch.bfloat16: 4e-3}
STOCK_ERROR_RATIO = 1.5
# What a wrongly computed gate must miss the same bound by.
CONTROL_MARGIN = 10.0
# Widths on and off a power of two, and Mini's.
HIDDEN_SIZES = (64, 300, 2304)
# Hidden-state and message dtypes: the run's (both residual outputs), and bf16 states.
STATE_DTYPES = ((torch.float32, torch.float32), (torch.bfloat16, torch.float32), (torch.bfloat16, torch.bfloat16))
# The projections as transformers pins them, and as a bf16 run casts them.
PROJECTION_DTYPES = (torch.float32, torch.bfloat16)
ROW_SHAPES = ((1, 1), (2, 19), (1, 130))
MODEL_FP32_TOL = 1e-4
_KERNEL_FUNCTIONS = (
    kernels._inputs_fwd_kernel,
    kernels._inputs_bwd_kernel,
    kernels._combine_fwd_kernel,
    kernels._combine_bwd_kernel,
)
_PROJECTIONS = ("down_proj", "forget_gate_proj", "message_gate_proj")


@contextlib.contextmanager
def knob(value: str):
    """The knob at ``value``; with it on, the gate must reach the kernels at least once, and with it off never."""
    previous = os.environ.get(KNOB)
    os.environ[KNOB] = value
    try:
        with mock.patch.object(family, "message_gate_combine", wraps=family.message_gate_combine) as kernel:
            yield
        assert kernel.called == (value == "1"), f"knob {value}: the kernel ran {kernel.call_count} times"
    finally:
        if previous is None:
            os.environ.pop(KNOB)
        else:
            os.environ[KNOB] = previous


def _module(hidden: int, projection_dtype: torch.dtype) -> torch.nn.Module:
    apply_inkling2_patches()
    torch.manual_seed(hidden)
    module = Inkling2LoopMessageGate(SimpleNamespace(hidden_size=hidden, loop_gate_rank=RANK, rms_norm_eps=EPS))
    with torch.no_grad():
        for name in _PROJECTIONS:
            getattr(module, name).weight.normal_(std=getattr(module, name).in_features ** -0.5)
    module = module.cuda()
    for name in _PROJECTIONS:
        getattr(module, name).to(projection_dtype)
    return module


def _inputs(rows, hidden, dtypes):
    """Hidden states and message as the looped layer hands them: unbound from a residual's queries and from the
    stacked four messages, so neither is contiguous."""
    generator = torch.Generator(device="cuda").manual_seed(hidden + rows[-1])
    hidden_states = (torch.randn(*rows, 3, hidden, generator=generator, device="cuda") * 3).unbind(-2)[1]
    message = (torch.randn(*rows, 4, hidden, generator=generator, device="cuda") * 2).unbind(-2)[2]
    hidden_states[0, 0] = 0  # An all-zero state, as a padded position's.
    return hidden_states.to(dtypes[0]), message.to(dtypes[1])


def _vjp(module, hidden_states, message, mode):
    """Output and the gradients of both inputs and the three projections for one fixed cotangent."""
    module = copy.deepcopy(module)
    module.zero_grad()
    hidden_states = hidden_states.detach().clone().requires_grad_()
    message = message.detach().clone().requires_grad_()
    with knob(mode):
        out = module(hidden_states, message)
    assert out.dtype == torch.float32, out.dtype
    cotangent = torch.randn(out.shape, generator=torch.Generator(device="cuda").manual_seed(1), device="cuda")
    out.backward(cotangent.to(out.dtype))
    grads = [hidden_states.grad, message.grad, *(getattr(module, name).weight.grad for name in _PROJECTIONS)]
    assert all(grad is not None for grad in grads), "a gradient is missing"
    return [out.detach(), *grads]


def _reference_vjp(module, hidden_states, message):
    """:func:`_vjp`'s values from upstream's formula with every operand in fp64, which the gate's own ``.float()``
    casts would round."""
    weights = [getattr(module, name).weight.detach().double().requires_grad_() for name in _PROJECTIONS]
    hidden_states = hidden_states.detach().double().requires_grad_()
    message = message.detach().double().requires_grad_()

    def norm(x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + module.norm.eps)

    gate = torch.nn.functional.linear(torch.cat([norm(hidden_states), norm(message)], dim=-1), weights[0])
    forget, gain = (torch.tanh(torch.nn.functional.linear(gate, weight)) for weight in weights[1:])
    out = (1 - forget) * hidden_states + gain * message
    cotangent = torch.randn(out.shape, generator=torch.Generator(device="cuda").manual_seed(1), device="cuda")
    out.backward(cotangent.double())
    return [out.detach(), hidden_states.grad, message.grad, *(weight.grad for weight in weights)]


def _worst(candidate, reference) -> float:
    assert len(candidate) == len(reference)
    return max(fro_rel_err(got, want) for got, want in zip(candidate, reference, strict=True) if want.norm() > 0)


def _case(hidden, rows, dtypes, projection_dtype):
    module = _module(hidden, projection_dtype)
    hidden_states, message = _inputs(rows, hidden, dtypes)
    reference = _reference_vjp(module, hidden_states, message)
    stock = _vjp(module, hidden_states, message, "0")
    return module, hidden_states, message, reference, _worst(stock, reference)


def _bound(dtypes, projection_dtype, stock: float) -> float:
    rounded = torch.bfloat16 in (*dtypes, projection_dtype)
    return max(FLOORS[torch.bfloat16 if rounded else torch.float32], STOCK_ERROR_RATIO * stock)


def test_kernels_match_fp64_no_worse_than_unfused(dtypes, projection_dtype):
    for hidden in HIDDEN_SIZES:
        for rows in ROW_SHAPES:
            module, hidden_states, message, reference, stock = _case(hidden, rows, dtypes, projection_dtype)
            fused = _worst(_vjp(module, hidden_states, message, "1"), reference)
            bound = _bound(dtypes, projection_dtype, stock)
            assert fused <= bound, f"hidden={hidden} rows={rows}: {fused} > {bound}"


def test_negative_controls_fail_the_comparison():
    """Swapped forget and message projections, and an eps of 1 (the states' mean square is 4 to 9), each miss the
    bound the kernels meet."""
    dtypes = (torch.float32, torch.float32)
    module, hidden_states, message, reference, stock = _case(300, (2, 19), dtypes, torch.float32)
    bound = _bound(dtypes, torch.float32, stock)
    swapped = copy.deepcopy(module)
    swapped.forget_gate_proj, swapped.message_gate_proj = swapped.message_gate_proj, swapped.forget_gate_proj
    miss = _worst(_vjp(swapped, hidden_states, message, "1")[:2], reference[:2])
    assert miss > CONTROL_MARGIN * bound, f"swapped gates stay within {miss} of the bound {bound}"
    module.norm.eps = 1.0
    loose = _worst(_vjp(module, hidden_states, message, "1"), reference)
    assert loose > CONTROL_MARGIN * bound, f"a wrong eps stays within {loose} of the bound {bound}"


def test_runs_repeat_bitwise():
    module, hidden_states, message, _, _ = _case(2304, (1, 130), (torch.float32, torch.float32), torch.bfloat16)
    first = _vjp(module, hidden_states, message, "1")
    second = _vjp(module, hidden_states, message, "1")
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def _clear_kernel_caches() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()


# Triton specializes an integer argument on divisibility by 16 and on 1, so 16 and 4096 rows are in beside odd counts.
ROW_COUNTS = ((1, 1), (1, 16), (1, 37), (3, 513), (1, 4096))
_SIZE_ARGS = ("hidden", "hidden_stride", "message_stride")


def test_no_compile_after_the_warm_up_for_any_row_count_or_layout():
    _clear_kernel_caches()
    states = (torch.bfloat16, torch.float32)
    warm_message_gate_kernels(torch.device("cuda"), states, states, 2304)
    warm = _compiled_binaries()
    assert warm > 0, "the warm-up compiled nothing"
    for projection_dtype in PROJECTION_DTYPES:
        module = _module(2304, projection_dtype)
        for dtypes in STATE_DTYPES:
            for rows in ROW_COUNTS:
                hidden_states, message = _inputs(rows, 2304, dtypes)
                _vjp(module, hidden_states, message, "1")
                _vjp(module, hidden_states.contiguous(), message.contiguous(), "1")
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after the warm-up"
    for fn in _KERNEL_FUNCTIONS:
        sizes = [p for p, name in zip(fn.params, fn.arg_names, strict=True) if name in _SIZE_ARGS]
        assert sizes and not any(p.is_constexpr for p in sizes), f"{fn.__name__} compiles per size"
        strides = [p for p in sizes if p.name != "hidden"]
        assert all(p.do_not_specialize for p in strides), f"{fn.__name__} specializes a row stride"


def test_a_removed_warm_up_is_caught_by_the_count():
    """Negative control: with no warm-up the first call compiles, so the count above would fail."""
    _clear_kernel_caches()
    _vjp(_module(2304, torch.float32), *_inputs((1, 37), 2304, (torch.float32, torch.float32)), "1")
    assert _compiled_binaries() > 0, (
        f"no binary counted after a cold call; caches hold {[len(fn.device_caches) for fn in _KERNEL_FUNCTIONS]}"
    )


def _tiny_mini() -> torch.nn.Module:
    apply_inkling2_patches()
    config = Inkling2LoopTextConfig(**{**TINY_INKLING2_LOOP_TEXT, "unpadded_vocab_size": 512})
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = Inkling2LoopForCausalLM(config).cuda().float()
    excite_messages(model)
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
    gates = [name for name in off_grads if "_message_gate." in name and off_grads[name].norm() > 0]
    assert len(gates) >= len(_PROJECTIONS), f"premise: the gate projections train, got {gates}"
    for name, grad in off_grads.items():
        if grad.norm() > 0:
            err = fro_rel_err(on_grads[name], grad)
            assert err <= MODEL_FP32_TOL, f"{name}: relative error {err}"


def test_the_model_warm_up_covers_a_step():
    model = _tiny_mini()
    _clear_kernel_caches()
    warm_message_gates(model)
    warm = _compiled_binaries()
    assert warm > 0, "the model warm-up compiled nothing"
    input_ids = torch.randint(0, 512, (1, 37), generator=torch.Generator().manual_seed(3)).cuda()
    _loss_and_grads(model, input_ids, "1", checkpointing=True)
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled in the step"


@gpu_test_main(exact_world_size=1, prefix="message_gate_kernels", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtypes in STATE_DTYPES:
        for projection_dtype in PROJECTION_DTYPES:
            name = "/".join(str(dtype).removeprefix("torch.") for dtype in (*dtypes, projection_dtype))
            record_check(
                checks,
                f"matches_fp64[{name}]",
                lambda: test_kernels_match_fp64_no_worse_than_unfused(dtypes, projection_dtype),
            )
    record_check(checks, "negative_controls", test_negative_controls_fail_the_comparison)
    record_check(checks, "repeatable", test_runs_repeat_bitwise)
    record_check(checks, "no_compile_after_warm_up", test_no_compile_after_the_warm_up_for_any_row_count_or_layout)
    record_check(checks, "no_warm_up_compiles_in_a_step", test_a_removed_warm_up_is_caught_by_the_count)
    for checkpointing in (False, True):
        record_check(
            checks,
            f"tiny_mini[checkpointing={checkpointing}]",
            lambda: test_tiny_mini_matches_with_the_kernels_off(checkpointing),
        )
    record_check(checks, "model_warm_up", test_the_model_warm_up_covers_a_step)
    return {"checks": checks}


if __name__ == "__main__":
    run()
