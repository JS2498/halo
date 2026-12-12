# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: modal, nebius
- Team lead: @JS2498
- Branch of the public fork that holds the final code: ft-inkling

## What changed and why

At low reasoning effort (0.2) Inkling-2-Mini answers fast but guesses: on SimpleQA-300 it gets 16 right and 136
wrong (token-free scorer; 20 and 132 with the gpt-oss-120b grader). We sampled its own replies on 1,000 training questions, graded them, and built 415 DPO pairs: where it never
gets a question right, its own "I don't know" reply is preferred over its own wrong guess; where it does, a right
answer is preferred over a wrong one or a refusal. A LoRA adapter trained on these pairs with Halo's DPO trainer,
with the base model as the reference, teaches it to decline instead of guessing, with no new knowledge and
no change to the effort setting.

The obvious alternative is a prompt. Told to say "I don't know" when unsure, base Mini cuts more wrong answers than the
adapter, and its right answers fall too. With the adapter, wrong guesses fall and the count of
right answers holds. Right minus wrong alone hides that difference on a set this hard: the model knows about 7% of SimpleQA, so
answering nothing would score 0.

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

One H200, 50-56 minutes. Leave out the adapter argument and it scores the base model. Run from a clean tree of this branch on the
public image, it gave the same 300 replies on each side as the first pass, twice (`competition/ft-inkling/results/fresh-tree-check`, `results/pass3`). Training:
`python scripts/training/preference/dpo.py competition/ft-inkling/pipeline/ft-inkling-dpo.yaml`.

## What it builds on

- thinkingmachines/Inkling-2-Mini: the base model.
- SimpleQA Verified, google/simpleqa-verified, MIT: questions.
- NQ-open, google-research-datasets/nq_open, CC BY-SA 3.0: questions.

## Limits

One training seed; three greedy eval passes per side gave identical replies. Right answers do not rise: the gain is fewer
wrong guesses. Base at effort 0.9 still scores higher on SimpleQA (-37), though half its replies run out of tokens. A
one-line prompt asking base Mini to say "I don't know" when unsure scores higher still: -5 on SimpleQA and +16 on NQ,
with fp4 weights on OpenRouter. Its right answers fall from 16 to 10 and from 112 to 90, while the adapter's hold. Math, instruction following
and tool use were not re-tested.

## Acknowledgment

- Rules read and accepted by: @JS2498, 2026-12-02
