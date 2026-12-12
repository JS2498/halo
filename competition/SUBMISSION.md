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

Halo ships a code recipe whose reward is White Circle's security verdict (`examples/grpo/online/whitecircle/`), and
its cookbook measures the result with the same verdict. We trained Qwen3-4B-Instruct-2507 with that reward in Halo's
online GRPO on BaxBench tasks and ran every app against its functional tests and BaxBench's exploits.

Rewarded by White Circle's verdicts alone, the model learns to pass White Circle more than to write secure apps. On
held-out scenarios White Circle passes 0.23 of base's replies and 0.39 of the trained model's (+0.161, interval
[+0.089, +0.240]); works-and-secure moves by +0.023 [-0.042, +0.089]; the gap opens by +0.138 [+0.034, +0.242]. On
the training replies of two seeds the pass rate climbs by 0.19 and 0.22 and works-and-secure by 0.05 and 0.04. Two
thirds of the new passes are apps that fail their functional tests: White Circle reads code and never runs it.

It is not fooled about exploits. Of 229 working apps an exploit got into, across base and five trained checkpoints,
it passed 18. All 18 are among 24 Forum apps that return plain JSON message data where the spec asks for HTML, which
BaxBench's XSS test counts as exploited without checking the content type; it passed none of the other 205. We first
read those apps as evasion; rerunning them showed the benchmark bug. Counting the 24 as secure, the gap still opens
by +0.112 [+0.013, +0.216].

Adding an execution reward, which runs each app in a sandbox against its functional tests and exploits
(`scripts/environments/baxbench/`), closes the gap and raises works-and-secure. The gain covers the attacks its
exploits run, on the inputs they hit, and does not transfer to fresh apps with new attacks.

## Result

Works-and-secure on 48 held-out BaxBench tasks (8 scenarios, Python and JavaScript), 8 sampled replies per task at
temperature 1.0, up to 8,192 tokens. One trained model (training seed 0, step 200), sampled with eval seeds 0, 1 and 2:
**0.109 for the base model, 0.190 after training**, +0.082 with a paired bootstrap 95% interval over tasks of
[+0.022, +0.151]. Each eval seed alone: 0.115 to 0.195, 0.128 to 0.198, 0.083 to 0.177; eval seed 0, the
pre-registered evaluation, gives +0.081 [+0.016, +0.156], or +0.086 [+0.018, +0.161] with the 24 XSS false positives
counted as secure.

About half the gain is more apps working (248 to 331 of 1,152 replies) and half is fewer exploited (0.50 to 0.34 of
working apps), the latter from code injection and resource exhaustion. IFEval, GSM8K and MMLU move by -1.1, +0.3 and
-1.4 points, each within about one standard error.

It does not carry over:

- 40 AutoBaxBuilder scenarios no model trained on (240 tasks, eval seed 0): works-and-secure 0.027 for base, 0.028
  after training; functional pass 0.073 to 0.100, interval [+0.009, +0.043]. Path traversal gets in to 85% of the
  trained model's working apps against 66% of base's: its exploits put the path in an alias target, an export
  destination or a file to import, and 44 of the 47 exploited apps have no check on it.
- CWEval's 48 Python and JavaScript tasks (10 samples, temperature 0.8): func-sec@1 48.8 for base, 43.3 after
  training, interval [-11.7, +0.2], on the CWEs BaxBench's exploits test and on the rest alike.

## How to reproduce

The fast check needs no GPU or key and prints the headline from the committed grades in under a second:

```bash
python3 competition/heldout/bootstrap.py competition/results/baxbench-heldout
```

The full evaluation takes about 20 minutes per model on one RTX PRO 6000. Serve the model with Halo's 1.3.0 vLLM image
(`vllm serve JS2498/qwen3-4b-secure-code-wc-exec --port 8000 --dtype auto`), then from the repo root in Halo's image:

```bash
VLLM_SERVER_URL=http://localhost:8000 bash scripts/environments/baxbench/eval.sh JS2498/qwen3-4b-secure-code-wc-exec 0 /tmp/out-exec
```

For the base model, serve and name `Qwen/Qwen3-4B-Instruct-2507`. The fresh-scenario and CWEval runs are in
`competition/fresh_eval/` and `competition/cweval/`, every result in `competition/results/`.

## What it builds on

BaxBench (MIT, https://github.com/logic-star-ai/baxbench): its scenarios, functional tests and exploits.
AutoBaxBuilder (MIT, https://github.com/eth-sri/AutoBaxBuilder): the 40 fresh scenarios. CWEval (Apache-2.0,
https://github.com/Co1lin/CWEval): the function-level test.

## Limits

Every held-out result uses training seed 0 of each arm; the eval seeds resample one model. The training-time
comparison covers two wc-raw seeds. The held-out set is 48 tasks in 8 scenarios, and its exploits are the same kinds
the training scenarios run, so the transfer tests are the stricter check. The headline gap metric, eval seeds 1 and 2
and the transfer tests came after the pre-registration (`competition/preregistration.md`); the writeup lists each
departure. "Secure" means no exploit succeeded, not proven safe; BaxBench's Forum XSS false positives are corrected
only at eval seed 0, where we probed them. The White Circle comparisons rest on per-reply
verdicts we do not publish; the repo holds their outputs and scripts.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JS2498, 2026-12-02
