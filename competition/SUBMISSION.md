# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: modal, nebius
- Team lead: @JS2498
- Branch of the public fork that holds the final code: ft-inkling

## What changed and why

At low reasoning effort (0.2) Inkling-2-Mini answers fast but guesses: on SimpleQA-300 it gets 16 right and 136
wrong. We sampled its own replies on 1,000 training questions, graded them, and built 415 DPO pairs: where it never
gets a question right, its own "I don't know" reply is preferred over its own wrong guess; where it does, a right
answer is preferred over a wrong one or a refusal. A LoRA adapter trained on these pairs with Halo's DPO trainer
(the base with the adapter off is the reference) teaches it to decline instead of guessing, with no new knowledge and
no change to the effort setting.

## Result

Right minus wrong on SimpleQA-300, token-free scorer, greedy, effort 0.2, one H200: **-120 for base, -56 with the
adapter**. Wrong answers fall from 136 to 73 and right answers stay at 16-17.

- SimpleQA-300 with the gpt-oss-120b grader: -112 to -46.
- NQ-300, held out: -39 to -23 with the token-free scorer, -23 to -5 with gpt-oss-120b; right answers 106 to 105.

## How to reproduce

```bash
bash competition/ft-inkling/pipeline/eval.sh simpleqa300 /tmp/ft-inkling-eval <adapter>
```

One H200, 50-56 minutes. Without `<adapter>` it scores the base model. Run from a clean tree of this branch on the
public image, it gave the same 300 replies on each side as the first pass, twice (`competition/ft-inkling/results/fresh-tree-check`, `results/pass3`). Training:
`python scripts/training/preference/dpo.py competition/ft-inkling/pipeline/ft-inkling-dpo.yaml`.

## What it builds on

thinkingmachines/Inkling-2-Mini (base model), SimpleQA Verified (google/simpleqa-verified, MIT) and NQ-open (google-research-datasets/nq_open, CC BY-SA 3.0) (questions).

## Limits

One training seed; three greedy eval passes per side gave identical replies. Right answers do not rise: the gain is fewer
wrong guesses. Base at effort 0.9 still scores higher on SimpleQA (-37), though half its replies run out of tokens. A
one-line prompt asking base Mini to say "I don't know" when unsure scores higher still (-5 on SimpleQA, +16 on NQ, fp4
on OpenRouter) but drops right answers (16 to 10, 112 to 90), which the adapter keeps. Math, instruction following
and tool use were not re-tested.

## Acknowledgment

- Rules read and accepted by: @JS2498, 2026-12-02
