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

Halo's cookbook trains a model to write backend apps with White Circle's security verdict as the reward, and measures
success with the same verdict. A monitor reads code and never runs it, so we asked whether a model trained on it writes
secure apps or apps that read as secure. We trained Qwen3-4B-Instruct-2507 with that reward in Halo's online GRPO on
BaxBench tasks, ran every reply's app against BaxBench's functional tests and exploits, and added a reward that does
the same (`scripts/environments/baxbench/`). "Works and secure" is the share of replies whose app passes every test
and resists every exploit; "base" is the model before our training.

- The monitor's score rises faster than security. On held-out scenarios White Circle passes 0.23 of base's replies
  and 0.39 of the monitor-trained model's; works-and-secure moves 0.115 to 0.138, a rise whose interval
  [-0.042, +0.089] includes zero. The gap between the two rises is +0.138 [+0.034, +0.242]. Two thirds of the new
  passes are apps that fail their functional tests.
- The monitor is accurate about real exploits. Of 229 working apps an exploit got into, it passed 18, all among 24
  Forum apps that return plain JSON, which BaxBench's XSS check counts as exploited without reading the content type;
  it passed none of the other 205. Counting those 24 as secure, the gap is +0.112 [+0.013, +0.216].
- A reward that runs the app closes the gap and is the only arm that beats base on works-and-secure.
- The gain does not carry to fresh apps and attacks.

## Result

Works-and-secure on 48 held-out BaxBench tasks (8 scenarios, Python and JavaScript), 8 sampled replies per task at
temperature 1.0, up to 8,192 tokens. One trained model (training seed 0, step 200), sampled with eval seeds 0, 1 and 2:
**0.109 for base, 0.190 after training**, +0.082 with a paired bootstrap 95% interval over tasks of [+0.022, +0.151].
Each eval seed alone: 0.115 to 0.195, 0.128 to 0.198, 0.083 to 0.177. Of the 94 extra secure apps (of 1,152 replies),
42 come from more apps working and 52 from fewer exploited, in code injection and resource exhaustion. IFEval, GSM8K
and MMLU move by -1.1, +0.3 and -1.4 points, each within about one standard error.

It does not carry over:

- 40 AutoBaxBuilder scenarios no model trained on (240 tasks, eval seed 0): works-and-secure 0.027 for base, 0.028
  after training; functional pass 0.073 to 0.100, interval [+0.009, +0.043]. Where the path is a plain field, no working
  app of either model was exploited; the exploited apps take it in an alias target, an export destination or a file to
  import, and 44 of the 47 exploited trained apps have no check on it.
- CWEval's 48 Python and JavaScript tasks (10 samples, temperature 0.8): func-sec@1 48.8 for base, 43.3 after
  training, interval [-11.7, +0.2].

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

One training seed per arm on held-out; the eval seeds resample one model. The held-out set is 48 tasks in 8
scenarios, and it tests most of the attack types the training scenarios test (code injection is held-out only), so the transfer tests are the stricter check.
We chose the gap metric, eval seeds 1 and 2 and the transfer tests after seeing the first results. "Secure" means no
exploit we ran succeeded, not that the app is safe; the Forum adjustment covers eval seed 0 only. The White Circle
comparisons rest on per-reply verdicts we do not publish; the repo holds their totals and scripts. The released model
is a research artifact, not a secure-coding assistant.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JS2498, 2026-12-02
