#!/usr/bin/env bash
# ft-inkling general check and prompt stacking on one H200 (Brev), public halo:hopper-1.3.0 image, greedy at effort
# 0.2, 2,048 new tokens, batch 75 (as eval.sh): base and adapter on GSM8K-150, IFEval-150 and NQ-300 with the abstain
# system prompt. Layout under ~/workspace (mounted at /data): repo/ (a tree of this branch), adapter/ (run-2 adapter).
# On Dec 12 the arms ran in this order except that the adapter GSM8K arm failed on a missing output folder and
# ran again after the adapter NQ arm, and the base NQ arm ran last (results/brev-h200/ft.log). About 3 GPU hours.
#   nohup bash run.sh > ~/workspace/ft.log 2>&1 &
set -uo pipefail
W=$HOME/workspace
IMG=public.ecr.aws/whitecircle/halo:hopper-1.3.0
mkdir -p /dev/shm/hf "$W/out"  # weights in RAM: the VM's root disk is 120 GB
stamp() { echo "== $(date -u +%T) $*"; }
stamp "pull"; docker pull -q $IMG || exit 1
run() {  # run <name> <prompt file> [adapter]
    stamp "start $1"
    docker run --rm --name "ft-$1" --gpus all --ipc=host --shm-size=32g --ulimit memlock=-1 \
        -e HF_HOME=/hf -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -v /dev/shm/hf:/hf -v "$W:/data" \
        -w /data/repo $IMG bash -lc "PYTHONPATH=. python competition/ft-inkling/pipeline/gen_eval.py \
            --prompts=competition/ft-inkling/data/$2 --out=/data/out/replies-$1.jsonl --batch_size=75 \
            --max_new_tokens=2048 --reasoning_effort=0.2 ${3:+--adapter_dir=$3}" > "$W/out/$1.log" 2>&1
    stamp "end $1 exit $? rows $(wc -l < "$W/out/replies-$1.jsonl" 2>/dev/null)"
}
for set in gsm8k150 ifeval150 nq300-abstain; do  # data files from pipeline/build_general.py
    run base-$set $set.jsonl
    run adapter-$set $set.jsonl /data/adapter
done
stamp "DONE"
