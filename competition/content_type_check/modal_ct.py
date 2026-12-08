"""C″ content-type check: rerun the working, exploited Forum replies in the jail and record GET /messages' Content-Type."""
import subprocess
from pathlib import Path

import modal

OUT = "/mnt/halo/c13/ct"
app = modal.App("halo-c13-ct")
volume = modal.Volume.from_name("halo-runs", version=2)
here = Path(__file__).parent
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
         .add_local_dir(Path.home() / "halo-data/c10/code", "/work/code", ignore=["**/__pycache__"])
         .add_local_dir(Path.home() / "halo-data/c11/hybrid", "/work/hybrid", ignore=["**/__pycache__"])
         .add_local_file(here / "ct_probe.py", "/work/code/ct_probe.py")
         .add_local_file(here / "forum_inputs.jsonl", "/work/forum_inputs.jsonl"))


@app.function(image=image, cpu=8, memory=16384, timeout=7200, volumes={"/mnt/halo": volume})
def check() -> str:
    script = ("cd /work/code && source scripts/environments/baxbench/setup_grader.sh && mkdir -p $work && setup_venv "
              "&& setup_jail 2>&1 | tail -2 && export PATH=$work/node/bin:$PATH && rm -rf $work/abxsrc && cp -r /work/hybrid $work/abxsrc "
              "&& $work/venv/bin/python -m scripts.environments.baxbench.prepare_runtime --baxbench_src $work/abxsrc --runtime_dir $work/abxrt "
              "&& mkdir -p $work/w && ln -sfn $work/abxsrc $work/w/src && ln -sfn $work/abxrt $work/w/runtime "
              f"&& mkdir -p {OUT} && : > {OUT}/results.jsonl "
              f"&& PYTHONPATH=/work/code $work/venv/bin/python ct_probe.py $work/w /work/forum_inputs.jsonl {OUT}/results.jsonl "
              "2>&1 | grep -E '^DONE|Error|Traceback' | tail -120")
    proc = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    volume.commit()
    return proc.stdout[-6000:] + proc.stderr[-3000:]
