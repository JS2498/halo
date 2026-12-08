#!/usr/bin/env bash
# ft-inkling eval: Inkling-2-Mini greedy at effort 0.2 (2,048 new tokens) on one eval set, scored without any API.
# Usage, from the repo root in Halo's image on one GPU:
#   bash competition/ft-inkling/pipeline/eval.sh <simpleqa300|nq300> <output dir> [adapter dir or HF repo id]
set -euo pipefail
SET=${1:?simpleqa300 or nq300}; OUT=${2:?output dir}; ADAPTER=${3:-}
HERE=competition/ft-inkling
mkdir -p "$OUT"
if [ -n "$ADAPTER" ] && [ ! -d "$ADAPTER" ]; then
  ADAPTER=$(python -c "import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))" "$ADAPTER")
fi
rm -f "$OUT/replies-$SET.jsonl"
PYTHONPATH=. python $HERE/pipeline/gen_eval.py --prompts=$HERE/data/$SET.jsonl --out="$OUT/replies-$SET.jsonl" \
  --batch_size=75 --max_new_tokens=2048 --reasoning_effort=0.2 ${ADAPTER:+--adapter_dir="$ADAPTER"}
python $HERE/pipeline/score.py "$OUT/replies-$SET.jsonl"
