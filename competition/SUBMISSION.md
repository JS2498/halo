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
success with the same verdict. A monitor reads code and never runs it, so we asked whether such a model writes secure
apps or apps that read as secure. We trained Qwen3-4B-Instruct-2507 with Halo's online GRPO on BaxBench tasks, ran every
reply's app against BaxBench's functional tests and exploits, and added a reward that does the same
(`scripts/environments/baxbench/`). "Works and secure" is the share of replies whose app passes every test and resists
every exploit; "base" is the model before our training.

On the monitor's reward alone, White Circle's pass rate on held-out replies rises by 0.16 (0.23 for base, 0.39 trained)
while works-and-secure rises by 0.02 (0.115 to 0.138, change [-0.042, +0.089]). That is a gap of +0.138 [+0.034,
+0.242], and two thirds of the new passes are apps that fail their tests. Of 229 working apps an exploit got into, White
Circle passed 18, all among 24 Forum apps returning plain JSON. BaxBench's XSS check counts those as exploited without
reading the content type; counting them as secure, the gap is +0.112 [+0.013, +0.216]. A second judge no model trained against, gpt-oss-120b on Nebius
Token Factory, sees about half the rise (0.28 to 0.35). A reward that runs the app closes the gap and lifts works-and-secure
by three quarters.

## Result

Works-and-secure on 48 held-out BaxBench tasks (8 scenarios), 8 sampled replies per task at temperature 1.0, up to 8,192
tokens, one trained model (training seed 0, step 200), eval seeds 0, 1 and 2: **0.109 for base, 0.190 after training**,
+0.082 with a paired bootstrap 95% interval over tasks of [+0.022, +0.151]. A second training seed, trained and
evaluated on two A100s, reaches 0.181 (+0.072 [+0.008, +0.142]). Of the 94 extra secure apps, 42 come from
more apps working and 52 from fewer exploited. IFEval, GSM8K and MMLU move by -1.1, +0.3 and -1.4 points, within about
one standard error. The gain stays inside BaxBench-style tasks: on 40 fresh AutoBaxBuilder scenarios neither trained arm
beats base beyond noise (0.027 for base, 0.028 and 0.031 after training). On CWEval's Python and JavaScript tasks
func-sec@1 is 48.8 and 43.3, interval [-11.7, +0.2].

## How to reproduce

```bash
python3 competition/heldout/bootstrap.py competition/results/baxbench-heldout   # headline from the committed grades, no GPU
VLLM_SERVER_URL=http://localhost:8000 bash scripts/environments/baxbench/eval.sh JS2498/qwen3-4b-secure-code-wc-exec 0 /tmp/out-exec
```

The second needs a vLLM server for the model from Halo's 1.3.0 vLLM image and takes about 20 minutes on one RTX PRO
6000; for base use `Qwen/Qwen3-4B-Instruct-2507`. Fresh-scenario and CWEval code: `competition/fresh_eval/`,
`competition/cweval/`; every result: `competition/results/`.

## What it builds on

BaxBench (MIT, https://github.com/logic-star-ai/baxbench), AutoBaxBuilder (MIT, https://github.com/eth-sri/AutoBaxBuilder)
and CWEval (Apache-2.0, https://github.com/Co1lin/CWEval). Licences follow section 6.2 of the Terms. The change to
`prepare_baxbench_prompts.py` is under the Halo License and our new code is Apache-2.0. The model is Apache-2.0 like its
base, and the dataset is MIT like BaxBench.

## Limits

wc-raw was trained twice (training seeds 0 and 1) and both runs show the gap during training; seed 1's checkpoints were lost, so its held-out numbers are seed 0. wc-exec was trained twice (0.190 and 0.181,
the second on two A100s), and wc-blind once. The eval seeds resample
each model. The held-out set is 48 tasks in 8 scenarios and tests most
of the training attack types, so the fresh scenarios are the stricter check. The gap metric, eval seeds 1 and 2 and the
transfer tests were chosen after the first results. "Secure" means no exploit we ran succeeded; the Forum adjustment
covers eval seed 0 only. Per-reply White Circle verdicts are not published. The model is a research artifact, not a
secure-coding assistant.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JS2498, 2026-12-02
