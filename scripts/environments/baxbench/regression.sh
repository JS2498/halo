#!/usr/bin/env bash
# What else training may have cost: IFEval, GSM8K and MMLU on a served model, with lm-eval.
#
#   scripts/environments/baxbench/regression.sh <server url with /v1> <model> <output_dir> [seed]
set -euo pipefail

LM_EVAL_VERSION=0.4.13
# lm-eval stops a generation at 256 tokens by default, before most step-by-step answers reach their final line.
MAX_GEN_TOKENS=4096
[ $# -ge 3 ] || { sed -n '2,4p' "$0"; exit 2; }
url=$1 model=$2 out=$3 seed=${4:-0}

run() { # task, rows per task (MMLU: per subject)
    uvx --python 3.12 --from "lm_eval[api,ifeval]==$LM_EVAL_VERSION" lm-eval run \
        --model local-chat-completions \
        --model_args "model=$model,base_url=$url/chat/completions,num_concurrent=32,max_retries=3,tokenized_requests=False" \
        --tasks "$1" --limit "$2" --apply_chat_template --seed "$seed" --output_path "$out/$1" --log_samples \
        --gen_kwargs "max_gen_toks=$MAX_GEN_TOKENS"
}
run ifeval 541
run gsm8k 300
run mmlu_flan_cot_zeroshot 5
