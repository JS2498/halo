#!/usr/bin/env bash
# ft-inkling run 2 on one Nebius H200 VM. Usage: run.sh build | smoke | train | eval_sqa | eval_nq
# Expects ~/work/repo.tgz (git archive of the ft-inkling worktree) and ~/work/ftA/ (config, pairs, gen_eval, eval sets).
set -euo pipefail
W=$HOME/work; D=/data; STAGE=${1:?stage}
IMG=halo-ft:hopper-1.3.0
run() {  # run <log name> <command...> in the image, detached from the ssh session by the caller's tmux
  docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 --shm-size=64g \
    -e PYTHONPATH=/workspace -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e HF_HOME=$D/hf -e HF_DATASETS_CACHE=$D/hf/datasets -e HALO_DATA_ROOT=$D -e TMPDIR=/tmp \
    -v $W/repo:/workspace -v $D:$D -w /workspace $IMG "$@"
}
case $STAGE in
  build)
    sudo mkdir -p $D && sudo chown "$USER" $D
    mkdir -p $W/repo $D/ftA && tar xzf $W/repo.tgz -C $W/repo && mkdir -p $W/repo/ftA && cp $W/ftA/* $W/repo/ftA/
    docker build -t $IMG -f $W/ftA/Dockerfile $W/ftA ;;
  smoke)
    run python scripts/training/preference/dpo.py /workspace/ftA/ft-inkling-dpo.yaml --max_steps=2 \
      --eval_strategy=no --save_strategy=no --output_dir=$D/ftA/dpo/smoke 2>&1 | tee $D/ftA/smoke.log ;;
  train)
    run python scripts/training/preference/dpo.py /workspace/ftA/ft-inkling-dpo.yaml "${@:2}" 2>&1 | tee $D/ftA/train.log ;;
  eval_sqa|eval_nq)
    set_name=${STAGE#eval_}; [ "$set_name" = sqa ] && f=simpleqa300 || f=nq300
    A=$(ls -d $D/ftA/dpo/run2/checkpoint-* | sort -t- -k2 -n | tail -1)
    : > /dev/null
    rm -f $D/ftA/eval-dpo-$f.jsonl
    run python /workspace/ftA/gen_eval.py --prompts=/workspace/ftA/$f.jsonl --out=$D/ftA/eval-dpo-$f.jsonl \
      --batch_size=75 --max_new_tokens=2048 --reasoning_effort=0.2 --adapter_dir=$A 2>&1 | tee $D/ftA/eval-$f.log ;;
esac
