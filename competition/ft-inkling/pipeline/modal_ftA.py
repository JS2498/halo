"""ft-inkling A step 1: 3 sampled replies (768 tokens) at effort 0.2 for 1,000 training questions on one H200, appended to
ftA/samples-effort0.2-k3-768.jsonl on the Volume (a rerun resumes). Launch from the `work` worktree with modal_spawn.sh."""

import subprocess
import threading
from pathlib import Path

import modal

ROOT = "/mnt/halo"
OUT = f"{ROOT}/ftA"
app = modal.App("halo-ftA-sample")
volume = modal.Volume.from_name("halo-runs", version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install whitehalo==1.3.0")
    .env({"PYTHONPATH": "/workspace", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": f"{ROOT}/hf",
          "HF_DATASETS_CACHE": f"{ROOT}/hf/datasets", "HALO_DATA_ROOT": ROOT})
)
if modal.is_local():
    for folder in ("halo", "scripts"):
        image = image.add_local_dir(Path.cwd() / folder, f"/workspace/{folder}", ignore=["**/__pycache__"])
    here = Path(__file__).parent
    for name in ("sample.py", "train_prompts_1000.jsonl"):
        image = image.add_local_file(here / name, f"/workspace/{name}")


def _commit_every(stop: threading.Event) -> None:
    while not stop.wait(300):
        volume.commit()


@app.function(image=image, gpu="H200", cpu=8, memory=96 * 1024, volumes={ROOT: volume}, timeout=240 * 60)
def sample() -> None:
    Path(OUT).mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    threading.Thread(target=_commit_every, args=(stop,), daemon=True).start()
    try:
        subprocess.run(["python", "/workspace/sample.py", "--prompts=/workspace/train_prompts_1000.jsonl",
                        f"--out={OUT}/samples-effort0.2-k3-768.jsonl", "--batch_size=100", "--samples=3",
                        "--max_new_tokens=768", "--reasoning_effort=0.2", "--seed=1"], cwd="/workspace", check=True)
    finally:
        stop.set()
        volume.commit()
