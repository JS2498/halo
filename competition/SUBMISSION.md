# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @JS2498
- Branch of the public fork that holds the final code: opt-inkling

## What changed and why

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

In an Inkling-2-Mini LoRA step at 8k tokens, small elementwise kernels took about 39% of the GPU time, and two of
Inkling 2's modules ran as chains of them. The weightless RMSNorm now runs through `F.rms_norm` in fp32 and casts
back, as upstream normalizes (`halo/models/families/inkling2.py`). The experts' softcapped SwiGLU becomes a third
activation of Halo's fused GLU kernel pair, with fp32 math and the two caps passed as its alpha and limit
(`halo/kernels/fused_glu.py`, `GluCombine.softcapped_silu`). Fewer launches and fewer round trips through memory
make every step faster, with the same losses and the same peak memory.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

2,354.1 tokens/s/GPU without the change and 2,747.7 with it, the geometric mean over the reference row's points:
+16.7%, with 8 of 9 points outside noise. One H200, Inkling-2-Mini LoRA (row `inkling2-mini-sft-lora-1gpu`),
UltraChat 200k, 25 steps, seed 42, 3 interleaved repeats per side after a discarded warm-up, measured with
`compare.py run` against base `b33183ca`. Every check passed on every repeat (finite loss, batch digests, order,
data, step-1 loss, loss band, loss mean).

| Point | Base tokens/s/GPU | With the change | Speedup |
|---|---|---|---|
| seq 1k, batch 1 | 974.3 | 1,046.1 | 1.074 |
| seq 1k, largest batch that fits (16) | 2,694.6 | 3,230.9 | 1.199 |
| seq 2k, batch 1 | 1,905.7 | 2,079.8 | within noise, counted as 1.0 |
| seq 2k, largest batch that fits (8) | 2,860.9 | 3,478.6 | 1.216 |
| seq 4k, batch 1 | 2,655.8 | 3,217.0 | 1.211 |
| seq 4k, largest batch that fits (5) | 2,894.8 | 3,515.4 | 1.214 |
| seq 8k, batch 1 | 2,743.5 | 3,324.5 | 1.212 |
| seq 8k, largest batch that fits (2) | 2,812.1 | 3,403.3 | 1.210 |
| seq 16k, batch 1 (also the largest batch) | 2,615.3 | 3,113.5 | 1.191 |
| seq 32k, batch 1 | does not fit | does not fit | not measured |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

One H200, about 2 minutes a launch. The full comparison is
`python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base b33183caa566f75af85d7d9d71b53f28ac91bd47`,
which took 3.5 hours on one H200 (`scripts/cloud/modal_reference_compare.py` runs it on Modal).

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

Nothing outside Halo: the change extends Halo's own fused GLU kernel.

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

At 2k tokens and batch 1 the gain is within noise, and at 1k tokens and batch 1 it is 7%: short rows leave little
elementwise work to save. Peak memory is unchanged. 32k tokens does not fit on one H200 with or without the change.
Measured on H200 only, and only on the LoRA row; a full fine-tune of Mini runs the same modules but was not measured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JS2498, 2026-12-02
