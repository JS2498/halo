#!/usr/bin/env bash
# One seed of the held-out evaluation, run from the repo root in Halo's training container against a vLLM server:
# sets up the grader, writes the held-out tasks and runs each reply's functional tests and exploits.
#
#   VLLM_SERVER_URL=http://<host>:8000 scripts/environments/baxbench/eval.sh <model> <seed> <output_dir> [flags]
#
# Serve with the 1.3.0 vLLM image: vllm serve <model> --port 8000 --dtype auto. Flags go to evaluate.py. The headline
# number is sampled.works_and_secure in <output_dir>/summary.json. No partner key is needed.
set -euo pipefail

[ $# -ge 3 ] || { sed -n '2,8p' "$0"; exit 2; }
model=$1 seed=$2 out=$3
shift 3
: "${VLLM_SERVER_URL:?set VLLM_SERVER_URL to the vLLM server, without /v1}"

source scripts/environments/baxbench/setup_grader.sh
mkdir -p "$work"
setup_venv
setup_jail
python scripts/before_training/prepare_baxbench_prompts.py --output-dir data/baxbench --languages python javascript

"$work/venv/bin/python" -m scripts.environments.baxbench.evaluate --base_url "${VLLM_SERVER_URL%/}/v1" --model "$model" \
    --seed "$seed" --tasks data/baxbench/heldout.jsonl --baxbench_src "$work/src" --runtime_dir "$work/runtime" \
    --output_dir "$out" "$@"
