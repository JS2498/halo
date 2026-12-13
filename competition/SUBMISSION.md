# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: modal, nebius, openrouter, lovable
- Team lead: @JS2498
- Branch of the public fork that holds the final code: ft-inkling

## Links

- Writeup: https://dpo-teaches-inkling-2-mini-to-say-i-dont-know.lovable.app
- Code: https://github.com/JS2498/halo/tree/ft-inkling
- Model (LoRA adapter): https://huggingface.co/JS2498/inkling-2-mini-abstain-dpo-lora
- Data: https://huggingface.co/datasets/JS2498/inkling-2-mini-abstain-dpo
- Post: https://x.com/JS_2498/status/2131873322053029955

## What changed and why

At low reasoning effort (0.2), Inkling-2-Mini answers fast but guesses: on SimpleQA-300 it gets 20 right and 132 wrong
(gpt-oss-120b grader). We sampled its own replies to 1,000 training questions, graded them, and built 415 DPO pairs
that prefer its own "I don't know" over its own wrong guess, and a right answer over a wrong one or a refusal. A LoRA
adapter trained on them with Halo's DPO trainer (`scripts/training/preference/dpo.py`, config
`competition/ft-inkling/pipeline/ft-inkling-dpo.yaml`) teaches it to decline instead of guessing, with no new data
source and no change to the effort setting. On SimpleQA, wrong answers fall by about half while the count of right
answers holds. The adapter also adds to a one-line "say I don't know" system prompt: on held-out NQ-300, with both
arms on the same setup, the prompt alone scores +26 and the prompt with the adapter +43, with 18 fewer wrong answers
for 1 fewer right. On GSM8K-150 math holds, and on IFEval-150 instruction following rises. The pipeline, eval and
results are in `competition/ft-inkling/`.

## Result

Adapter and abstain prompt on held-out NQ-300, gpt-oss-120b grader, greedy, effort 0.2, one H200:

| NQ-300, gpt-oss-120b grader | Right | Wrong | Right minus wrong |
|---|---|---|---|
| Base | 109 | 132 | -23 |
| Adapter | 110 | 115 | -5 |
| Base + prompt | 93 | 67 | +26 |
| Adapter + prompt | 92 | 49 | **+43** |

The two prompt rows ran together on one H200 on Dec 12; the first two are the earlier passes, with the same image,
script and settings. With the token-free scorer the four rows are -39, -23, +22 and +36. Against base + prompt, the
adapter + prompt does better on 27 questions and worse on 12 (sign test p 0.024). On OpenRouter with fp4 weights, base
Mini with the prompt scored +16, a cross-check on a different stack.

SimpleQA-300 with the token-free scorer, the run command's metric: **-120 for base, -56 with the adapter**. Wrong
answers fall from 136 to 73 and right answers stay at 16-17. With the gpt-oss-120b grader: -112 to -46, right answers
20 to 22. The prompt was not run with the adapter on SimpleQA; alone on OpenRouter it scores -5 by answering 25 of 300
questions.

General ability, 150 items each, same setup:

| General ability | Base | Adapter |
|---|---|---|
| GSM8K, last boxed or bold number | 144 (96.0%) | 143 (95.3%) |
| GSM8K, last number in the reply | 142 (94.7%) | 137 (91.3%) |
| IFEval, prompt-level strict / loose | 82.7% / 84.0% | 87.3% / 90.7% |
| IFEval, instruction-level strict / loose | 84.5% / 85.3% | 89.2% / 91.4% |
| Replies cut at 2,048 tokens (GSM8K, IFEval) | 0, 11 | 0, 9 |

The last-number rule marks a right bold answer wrong when a check line or an aside follows it ("Check: 100 queens +
200 babies + 400 workers = 700"). That happens to 6 adapter replies and 2 base replies, so reading the bold answer
helps the adapter more; we report both. IFEval counts a cut reply as a failure. On the 136 prompts neither side cut,
prompt-level strict is 123 for base and 127 for the adapter, and loose 125 and 133. Pairwise, strict passes 9 prompts
only for the adapter and 2 only for base (p 0.065); loose, 12 and 1 (p 0.003).

## How to reproduce

```bash
bash competition/ft-inkling/pipeline/eval.sh simpleqa300 /tmp/ft-inkling-eval JS2498/inkling-2-mini-abstain-dpo-lora
```

One H200, 50-56 minutes. Leave out the adapter argument and it scores the base model. Run from a clean tree of this
branch on the public image, it gave the same 300 replies on each side as the first pass, twice
(`competition/ft-inkling/results/fresh-tree-check`, `results/pass3`). Training:
`python scripts/training/preference/dpo.py competition/ft-inkling/pipeline/ft-inkling-dpo.yaml`.

The prompt stacking and the general check run in the same image on one H200, about 3 hours for all six arms.
`competition/ft-inkling/pipeline/brev/run.sh` runs them, and the results are in
`competition/ft-inkling/results/brev-h200`:

```bash
H=competition/ft-inkling
python $H/pipeline/build_general.py   # data/gsm8k150, ifeval150 and nq300-abstain (NQ-300 + the system prompt)
for set in nq300-abstain gsm8k150 ifeval150; do
  PYTHONPATH=. python $H/pipeline/gen_eval.py --prompts=$H/data/$set.jsonl --out=out/replies-base-$set.jsonl \
    --batch_size=75 --max_new_tokens=2048 --reasoning_effort=0.2
  PYTHONPATH=. python $H/pipeline/gen_eval.py --prompts=$H/data/$set.jsonl --out=out/replies-adapter-$set.jsonl \
    --batch_size=75 --max_new_tokens=2048 --reasoning_effort=0.2 --adapter_dir=<adapter dir>
done
python $H/pipeline/score.py out/replies-*-nq300-abstain.jsonl
for arm in base adapter; do  # gpt-oss-120b on Nebius Token Factory, key in NEBIUS_TOKENFACTORY_API_KEY
  python $H/pipeline/grade_samples.py out/replies-$arm-nq300-abstain.jsonl out/g-$arm-nq300-abstain.jsonl
done
python $H/pipeline/score_general.py out/replies-*-gsm8k150.jsonl out/replies-*-ifeval150.jsonl  # lm_eval[ifeval]
```

## What it builds on

- thinkingmachines/Inkling-2-Mini: the base model.
- SimpleQA Verified, google/simpleqa-verified, MIT: questions.
- NQ-open, google-research-datasets/nq_open, CC BY-SA 3.0: questions.

## Limits

One training seed for the adapter; three greedy eval passes per side gave identical replies. Right answers do not
rise: the gain is fewer wrong guesses. Base at effort 0.9 still scores higher on SimpleQA (-37 token-free, -34 with
gpt-oss-120b), though half its replies run out of tokens. The prompt costs right answers with or without the adapter:
on NQ, 109 to 93 for base and 110 to 92 for the adapter. The prompt and the adapter together ran on NQ-300 only, once
per arm. Generation runs through transformers, not vLLM: the public Inkling vLLM image has no Mini architecture. The
general sets are 150 items each, and the GSM8K figure depends on how the answer is read. In IFEval, the prompt with
key 1122 asks for at least 4 "#", which lm-eval's letter check swaps for a random letter; the scorer seeds it, and the
prompt-level figures move by one prompt with the seed. Tool use was not tested.

## Acknowledgment

- Rules read and accepted by: @JS2498, 2026-12-02
