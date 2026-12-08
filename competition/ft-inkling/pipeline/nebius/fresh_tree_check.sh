#!/usr/bin/env bash
# ft-inkling fresh-tree check: the manifest's run.command on the public image, adapter then base.
set -uo pipefail
IMG=public.ecr.aws/whitecircle/halo:hopper-1.3.0
sudo mkdir -p /data && sudo chown "$USER" /data && mkdir -p /data/repo /data/out /data/hf
tar xzf ~/repo.tgz -C /data/repo && cp -r ~/checkpoint-75 /data/adapter
sudo docker pull $IMG > /data/out/pull.log 2>&1
one() {  # one <name> [adapter]
  s=$(date +%s)
  sudo docker run --rm --gpus all --ipc=host --shm-size=64g -e HF_HOME=/data/hf -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v /data/repo:/workspace -v /data:/data -w /workspace $IMG \
    bash competition/ft-inkling/pipeline/eval.sh simpleqa300 /data/out/$1 ${2:-} > /data/out/$1.log 2>&1
  echo "$1 exit=$? seconds=$(( $(date +%s) - s ))" >> /data/out/status.txt
}
one adapter /data/adapter
one base
echo ALLDONE >> /data/out/status.txt
