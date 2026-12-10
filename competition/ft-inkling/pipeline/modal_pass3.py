"""ft-inkling third eval pass: the manifest's run.command (eval.sh simpleqa300) from a clean tree of the ft-inkling
branch on the public halo:hopper-1.3.0 image, one H200 per side. Outputs to /mnt/halo/ftA/pass3/<side> on the Volume.
Launch from this directory: modal deploy, then spawn run("adapter") and run("base")."""

import subprocess
import time
from pathlib import Path

import modal

ROOT = "/mnt/halo"
OUT = f"{ROOT}/ftA/pass3"
HERE = Path(__file__).parent
app = modal.App("halo-ftA-pass3")
volume = modal.Volume.from_name("halo-runs", version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": f"{ROOT}/hf", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HUB_OFFLINE": "1"})
    .add_local_dir(HERE / "repo", "/workspace", ignore=["**/__pycache__"])
    .add_local_dir(HERE / "adapter", "/adapter")
)


@app.function(image=image, gpu="H200", cpu=4, memory=80 * 1024, volumes={ROOT: volume}, timeout=95 * 60)
def run(side: str) -> None:
    out = Path(OUT) / side
    out.mkdir(parents=True, exist_ok=True)
    cmd = ["bash", "competition/ft-inkling/pipeline/eval.sh", "simpleqa300", str(out)]
    if side == "adapter":
        cmd.append("/adapter")
    start = time.time()
    with open(out / "eval.log", "w") as log:
        code = subprocess.run(cmd, cwd="/workspace", stdout=log, stderr=subprocess.STDOUT).returncode
    (out / "status.txt").write_text(f"{side} exit={code} seconds={int(time.time() - start)}\n")
    volume.commit()
