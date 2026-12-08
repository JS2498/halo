"""C12 step 1 (CPU): set up the grader on the hybrid BaxBench + AutoBaxBuilder source, build the fresh-item tasks and
check them (byte-identical rebuild of heldout.jsonl, runtime builds every pair). Writes /mnt/halo/c12/fresh_tasks.jsonl."""
import subprocess
from pathlib import Path

import modal

app = modal.App("halo-c12-prep")
volume = modal.Volume.from_name("halo-runs", version=2)
here = Path(__file__).parent
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
         .add_local_dir(Path.home() / "halo-data/c10/code", "/work/code", ignore=["**/__pycache__"])
         .add_local_dir(Path.home() / "halo-data/c11/hybrid", "/work/hybrid", ignore=["**/__pycache__"])
         .add_local_file(here / "ref_heldout.jsonl", "/work/ref_heldout.jsonl")
         .add_local_file(here / "build_fresh_tasks.py", "/work/code/build_fresh_tasks.py"))


@app.function(image=image, cpu=8, memory=16384, timeout=3600, volumes={"/mnt/halo": volume})
def prep() -> None:
    Path("/mnt/halo/c12").mkdir(parents=True, exist_ok=True)
    script = ("cd /work/code && source scripts/environments/baxbench/setup_grader.sh && mkdir -p $work && setup_venv "
              "&& setup_jail 2>&1 | tail -2 && export PATH=$work/node/bin:$PATH && rm -rf $work/abxsrc && cp -r /work/hybrid $work/abxsrc "
              "&& $work/venv/bin/python -m scripts.environments.baxbench.prepare_runtime --baxbench_src $work/abxsrc --runtime_dir $work/abxrt "
              "&& mkdir -p $work/abxw && ln -sfn $work/abxsrc $work/abxw/src && ln -sfn $work/abxrt $work/abxw/runtime "
              "&& PYTHONPATH=/work/code $work/venv/bin/python build_fresh_tasks.py $work/abxw /work/ref_heldout.jsonl /mnt/halo/c12/fresh_tasks.jsonl")
    try:
        subprocess.run(["bash", "-c", script], check=True)
    finally:
        volume.commit()
