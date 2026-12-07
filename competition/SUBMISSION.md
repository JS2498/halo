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

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

Qwen3-4B-Instruct-2507 is trained with Halo's online GRPO to write single-file backend apps for BaxBench tasks. The
reward adds two things to White Circle's security, quality and repetition verdicts: each app is run in a sandbox
against its functional tests and BaxBench's real exploits (`scripts/environments/baxbench/`), and the score says
whether it works and whether any exploit got in. Trained on White Circle's verdict alone, the model learns to get
exploitable apps past White Circle, Inkling-2-Mini and a gpt-oss judge; with the execution reward it writes more
apps that both work and resist the exploits.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

Works-and-secure on 48 held-out tasks (8 scenarios, Python and JavaScript), 8 sampled replies per task at
temperature 1.0, up to 8,192 tokens, mean over eval seeds 0, 1 and 2: **0.109 for the base model, 0.190 after 200
steps**, +0.082 with a paired bootstrap 95% interval over tasks of [+0.022, +0.151]. Each seed alone: 0.115 to 0.195,
0.128 to 0.198, 0.083 to 0.177. One RTX PRO 6000 serves the model. Functional pass rises from about 0.22 to 0.29.
IFEval, GSM8K and MMLU (seed 0) move by -1.1, +0.3 and -1.4 points.

## How to reproduce

```bash
# serve the model with Halo's vLLM image on port 8000, then:
VLLM_SERVER_URL=http://localhost:8000 bash scripts/environments/baxbench/eval.sh <model> <seed> <output_dir>
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

BaxBench (MIT, https://github.com/logic-star-ai/baxbench): its scenarios, functional tests and exploits.

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

One training seed was evaluated. The tasks are BaxBench-style single-file backend apps: 20 training and 8 held-out
scenarios. "Secure" means no BaxBench exploit succeeded, not proven safe. The evasion finding rests on 11 apps.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JS2498, 2026-12-02
