# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: modal, nebius, lovable
- Team lead: @JS2498
- Branch of the public fork that holds the final code: ft-inkling

## What changed and why

At low reasoning effort (0.2), Inkling-2-Mini answers fast but guesses: on SimpleQA-300 it gets 20 right and 132 wrong
(gpt-oss-120b grader). We sampled its own replies to 1,000 training questions, graded them, and built 415 DPO pairs
that prefer its own "I don't know" over its own wrong guess, and a right answer over a wrong one or a refusal. A LoRA
adapter trained on them with Halo's DPO trainer (`scripts/training/preference/dpo.py`, config
`competition/ft-inkling/pipeline/ft-inkling-dpo.yaml`) teaches it to decline instead of guessing, with no new data
source and no change to the effort setting. Wrong answers fall by about half while the count of right answers holds,
on SimpleQA and on a held-out NQ set. A one-line "say I don't know" prompt scores higher on right minus wrong only by
declining almost everything: on SimpleQA it answers 25 of 300 questions, and on NQ it loses 22 right answers. The
pipeline, eval and results are in `competition/ft-inkling/`.

## Result

Right minus wrong on SimpleQA-300, token-free scorer, greedy, effort 0.2, one H200: **-120 for base, -56 with the
adapter**. Wrong answers fall from 136 to 73 and right answers stay at 16-17.

- SimpleQA-300 with the gpt-oss-120b grader: -112 to -46.
- NQ-300, held out: -39 to -23 with the token-free scorer, -23 to -5 with gpt-oss-120b; right answers 106 to 105.
- Prompt-only baseline (base Mini on OpenRouter, fp4, gpt-oss-120b grades), without and with the instruction:
  SimpleQA-300 -122 to -5, right answers 16 to 10; NQ-300 -25 to +16, right answers 112 to 90.

## How to reproduce

```bash
bash competition/ft-inkling/pipeline/eval.sh simpleqa300 /tmp/ft-inkling-eval JS2498/inkling-2-mini-abstain-dpo-lora
```

One H200, 50-56 minutes. Leave out the adapter argument and it scores the base model. Run from a clean tree of this
branch on the public image, it gave the same 300 replies on each side as the first pass, twice
(`competition/ft-inkling/results/fresh-tree-check`, `results/pass3`). Training:
`python scripts/training/preference/dpo.py competition/ft-inkling/pipeline/ft-inkling-dpo.yaml`.

## What it builds on

- thinkingmachines/Inkling-2-Mini: the base model.
- SimpleQA Verified, google/simpleqa-verified, MIT: questions.
- NQ-open, google-research-datasets/nq_open, CC BY-SA 3.0: questions.

## Limits

One training seed; three greedy eval passes per side gave identical replies. Right answers do not rise: the gain is
fewer wrong guesses. Base at effort 0.9 still scores higher on SimpleQA (-37 token-free, -34 with gpt-oss-120b),
though half its replies run out of tokens. A one-line prompt asking base Mini to say "I don't know" when unsure scores
higher still: -5 on SimpleQA and +16 on NQ, with fp4 weights on OpenRouter. Its right answers fall from 16 to 10 and
from 112 to 90, while the adapter's count holds. The adapter and the prompt together were not tested; that is the next
step, about $10 of H200 time on SimpleQA-300. Math, instruction following and tool use were not re-tested.

## Acknowledgment

- Rules read and accepted by: @JS2498, 2026-12-02
