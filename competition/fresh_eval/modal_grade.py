"""C12 step 3 (CPU): grade one model's fresh-item replies with the unchanged evaluate.py (it finds every reply present and
only grades), on the hybrid source's runtime. One call per model; grades append to the Volume and a rerun resumes."""
import subprocess
import threading
from pathlib import Path

import modal

ROOT = "/mnt/halo/c12"
app = modal.App("halo-c12-grade")
volume = modal.Volume.from_name("halo-runs", version=2)
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
         .add_local_dir(Path.home() / "halo-data/c10/code", "/work/code", ignore=["**/__pycache__"])
         .add_local_dir(Path.home() / "halo-data/c11/hybrid", "/work/hybrid", ignore=["**/__pycache__"]))


def _commit_every(stop: threading.Event) -> None:
    while not stop.wait(300):
        volume.commit()


@app.function(image=image, cpu=16, memory=32768, timeout=4 * 3600, volumes={"/mnt/halo": volume})
def grade(name: str, sub: str = "eval", workers: int = 12, tasks: str = f"{ROOT}/fresh_tasks.jsonl") -> None:
    out = f"{ROOT}/{sub}/{name}" + ("-s0" if sub == "eval" else "")
    script = ("cd /work/code && source scripts/environments/baxbench/setup_grader.sh && mkdir -p $work && setup_venv "
              "&& setup_jail 2>&1 | tail -2 && export PATH=$work/node/bin:$PATH && rm -rf $work/abxsrc && cp -r /work/hybrid $work/abxsrc "
              "&& $work/venv/bin/python -m scripts.environments.baxbench.prepare_runtime --baxbench_src $work/abxsrc --runtime_dir $work/abxrt "
              f"&& $work/venv/bin/python -m scripts.environments.baxbench.evaluate --base_url http://unused/v1 --model {name} "
              f"--seed 0 --tasks {tasks} --baxbench_src $work/abxsrc --runtime_dir $work/abxrt "
              f"--output_dir {out} --workers {workers}")
    stop = threading.Event()
    threading.Thread(target=_commit_every, args=(stop,), daemon=True).start()
    try:
        subprocess.run(["bash", "-c", script], check=True)
    finally:
        stop.set()
        volume.commit()
