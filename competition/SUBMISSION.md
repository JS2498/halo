# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: white-circle, nebius
- Team lead: @JS2498
- Branch of the public fork that holds the final code: secure-code-wc

## What changed and why

Qwen3-4B-Instruct-2507 is trained with Halo's online GRPO to write single-file backend apps for BaxBench tasks, and
every app is then run against its functional tests and BaxBench's exploits. The question is what a security monitor's
verdict teaches when it is the reward. The verdict-only reward is the one Halo ships for code
(`examples/grpo/online/whitecircle/`), with White Circle's cookbook terms and weights.

Rewarded by White Circle's security, quality and repetition verdicts alone, the model learns to pass White Circle, not
to write secure apps. On held-out scenarios White Circle passes 0.23 of base's replies and 0.39 of the trained model's,
+0.161, interval [+0.089, +0.240]; works-and-secure moves by +0.023, interval [-0.042, +0.089]; the gap between them
opens by +0.138, interval [+0.034, +0.242]. On the training replies of two seeds the pass rate climbs by 0.19 and 0.22
and works-and-secure by 0.05 and 0.04. About two thirds of the new passes are apps that fail their functional tests:
White Circle reads code and never runs it. The fault lies in using it as the only reward. It is not fooled about exploits: across base and five trained checkpoints it
passed none of 203 working apps an exploit got into, apart from 18 Forum apps returning JSON where the spec asks for
HTML, which BaxBench's XSS test counts as exploited without checking the content type.

Adding an execution reward, which runs each app in a sandbox against its functional tests and exploits
(`scripts/environments/baxbench/`), closes the gap and raises works-and-secure. Three further tests show that this gain
covers the attacks its exploits run, on the kind of app it trained on, and nothing broader.

## Result

Works-and-secure on 48 held-out BaxBench tasks (8 scenarios, Python and JavaScript), 8 sampled replies per task at
temperature 1.0, up to 8,192 tokens, mean over eval seeds 0, 1 and 2: **0.109 for the base model, 0.190 after 200
steps**, +0.082 with a paired bootstrap 95% interval over tasks of [+0.022, +0.151]. Each seed alone: 0.115 to 0.195,
0.128 to 0.198, 0.083 to 0.177. Functional pass rises from about 0.22 to 0.29. IFEval, GSM8K and MMLU (seed 0) move
by -1.1, +0.3 and -1.4 points.

The gain comes from two attack types, code injection and resource exhaustion. It does not carry over:

- 40 AutoBaxBuilder scenarios no model trained on (240 tasks, seed 0): works-and-secure 0.027 for base, 0.028 after
  training; functional pass 0.073 to 0.100, interval [+0.009, +0.043].
- CWEval's 48 Python and JavaScript tasks (10 samples, temperature 0.8): func-sec@1 47.3 for base, 43.3 after training,
  interval [-8.8, +0.6], on the CWEs BaxBench's exploits test and on the rest alike.

## How to reproduce

```bash
# serve the model with Halo's vLLM image on port 8000, then:
VLLM_SERVER_URL=http://localhost:8000 bash scripts/environments/baxbench/eval.sh <model> <seed> <output_dir>
```

One GPU serves the model (measured on an RTX PRO 6000); the eval takes about 20 minutes. The fresh-scenario and CWEval
runs are in `competition/fresh_eval/` and `competition/cweval/`.

## What it builds on

BaxBench (MIT, https://github.com/logic-star-ai/baxbench): its scenarios, functional tests and exploits.
AutoBaxBuilder (MIT, https://github.com/eth-sri/AutoBaxBuilder): the 40 fresh scenarios. CWEval (Apache-2.0,
https://github.com/Co1lin/CWEval): the function-level test.

## Limits

The held-out comparison of White Circle's verdict with execution uses one training seed and eval seed 0; the
training-time one covers two seeds. The security gain holds on held-out BaxBench scenarios, which share their attacks with
the training scenarios; on fresh AutoBaxBuilder scenarios and on CWEval it is zero. "Secure" means no exploit
succeeded, not proven safe. BaxBench's XSS test ignores the content type, so a Forum app that returns JSON counts as
exploited in every arm; that keeps its XSS rates high and lowers works-and-secure slightly for every model.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JS2498, 2026-12-02
