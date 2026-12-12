# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal, lovable
- Team lead: @JS2498
- Branch of the public fork that holds the final code: opt-inkling

## Links

- Writeup: https://fasterlorapost-trainingforinkling-2-mini.lovable.app
- Code: https://github.com/JS2498/halo/tree/opt-inkling
- Post: https://x.com/JS_2498/status/2131871526026870946

## What changed and why

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

Five changes speed up Inkling 2's fine-tuning step without changing what it computes:

- the weightless RMSNorm runs through `F.rms_norm` (`halo/models/families/inkling2.py`);
- the experts' softcapped SwiGLU is a third activation of Halo's fused GLU kernel pair (`halo/kernels/fused_glu.py`);
- the softcapped LM head runs on Liger's fused linear cross-entropy over the kept vocabulary rows
  (`halo/model_loading/liger/cross_entropy.py`);
- a Triton kernel runs the attention residuals (`halo/kernels/attention_residual.py`);
- a Triton kernel runs the message gates (`halo/kernels/message_gate.py`).

Why it is better: a profile of the row showed the step spending more GPU time on small fp32 elementwise kernels and
the casts around them than on the expert matrix multiplies. These changes do that work in fewer launches, with the
fp32 math in registers instead of fp32 copies in memory. The fused loss also never builds the fp32 logits, which is
what lets seq 32k fit. Each new Triton kernel compiles at model load, can be switched off, and has a GPU test against
an fp64 reference with negative controls. The losses stay inside the kit's limits on every repeat. The profiles,
previews and first kit run behind each change are in `competition/results/opt-inkling-experiments/`.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

2,420.4 tokens/s/GPU without the change and 3,288.9 with it, the geometric mean over the reference row's points:
+35.9% (gain 1.3588), with 8 of 9 points outside noise. One H200, Inkling-2-Mini LoRA (row
`inkling2-mini-sft-lora-1gpu`), UltraChat 200k, 25 steps, seed 42, 3 interleaved repeats per side after a discarded
warm-up, measured with `compare.py run` against base `b33183ca`. Every check passed on every repeat (finite loss,
batch digests, order, data, step-1 loss, loss band, loss mean). Logs, report and `result.json` are in
`competition/results/opt-inkling-fe5adbe0/`.

| Point | Base tokens/s/GPU | With the change | Speedup | Peak GiB, base/head |
|---|---|---|---|---|
| seq 1k, batch 1 | 1,092.1 | 1,122.9 | within noise, counted as 1.0 | 53.6 / 51.0 |
| seq 1k, largest batch that fits (16) | 2,708.2 | 3,962.2 | 1.463 | 119.2 / 76.8 |
| seq 2k, batch 1 | 2,112.2 | 2,257.1 | 1.069 | 58.0 / 52.7 |
| seq 2k, largest batch that fits (8) | 2,876.3 | 4,330.5 | 1.506 | 119.2 / 76.8 |
| seq 4k, batch 1 | 2,687.0 | 3,741.5 | 1.392 | 66.7 / 56.2 |
| seq 4k, largest batch that fits (5) | 2,907.8 | 4,390.6 | 1.510 | 136.6 / 83.7 |
| seq 8k, batch 1 | 2,748.3 | 4,088.9 | 1.488 | 84.2 / 63.0 |
| seq 8k, largest batch that fits (2) | 2,822.7 | 4,206.7 | 1.490 | 119.2 / 76.8 |
| seq 16k, batch 1 (also the largest batch) | 2,618.0 | 3,767.5 | 1.439 | 119.2 / 76.8 |
| seq 32k, batch 1 | does not fit | fits (104.4 GiB) | not measured | - / 104.4 |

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

Nothing outside Halo and its pinned dependencies: the changes extend Halo's fused GLU kernel and its Liger fused-loss path.

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

At 1k tokens and batch 1 the gain is within noise, and at 2k tokens and batch 1 it is 6.9%: short steps are
launch-bound, and they vary across hosts on the base alone, so their scores can move on a rerun. Seq 32k fits only with the change, so it has no speedup to report. The batch sizes are the base's largest;
the lower peak memory would allow larger batches, which were not measured. Measured on H200 only, and only on the LoRA
row; a full fine-tune of Mini runs the same modules but was not measured.

The kit measured commit `fe5adbe0`. Two fixes came after it, and neither touches the steps the kit times. A forward
that returns logits now applies the softcap in fp32, as upstream does, and the attention-residual warm-up now covers
frozen queries, so the LoRA row compiles nothing in step 1. Their tests and logs are in
`competition/results/opt-inkling-review-fixes/`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JS2498, 2026-12-02
