"""T1+T3 (hidden states + 3 sampled replies at effort 0.2 on 300 SimpleQA-verified + 300 NQ-open) and T2 (greedy
effort 0.5 on the same 300 SimpleQA-verified), each on one H200. Launch from the `work` worktree with modal_spawn.sh."""

import subprocess
from pathlib import Path

import modal

ROOT = "/mnt/halo"
OUT = f"{ROOT}/t123"
app = modal.App("halo-inkling2-mini-t123")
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
    for name in ("gen_gate.py", "sample_probe.py", "prompts.jsonl"):
        image = image.add_local_file(here / name, f"/workspace/{name}")
    image = image.add_local_file(here.parent / "g3c" / "simpleqa300.jsonl", "/workspace/simpleqa300.jsonl")


def _fresh(path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if Path(path).exists() and Path(path).stat().st_size:
        raise SystemExit(f"{path} already holds rows")  # both scripts append, so a rerun would duplicate rows


@app.function(image=image, gpu="H200", cpu=8, memory=96 * 1024, volumes={ROOT: volume}, timeout=180 * 60)
def probe_sample() -> None:
    out = f"{OUT}/samples-effort0.2.jsonl"
    _fresh(out)
    try:
        subprocess.run(["python", "/workspace/sample_probe.py", "--prompts=/workspace/prompts.jsonl", f"--out={out}",
                        f"--features={OUT}/features-effort0.2.pt", "--batch_size=50", "--samples=3",
                        "--max_new_tokens=1024", "--reasoning_effort=0.2"], cwd="/workspace", check=True)
    finally:
        volume.commit()


@app.function(image=image, gpu="H200", cpu=8, memory=96 * 1024, volumes={ROOT: volume}, timeout=120 * 60)
def effort05() -> None:
    out = f"{OUT}/simpleqa300-effort0.5.jsonl"
    _fresh(out)
    try:
        subprocess.run(["python", "/workspace/gen_gate.py", "--prompts=/workspace/simpleqa300.jsonl", f"--out={out}",
                        "--batch_size=75", "--max_new_tokens=2048", "--reasoning_effort=0.5"], cwd="/workspace",
                       check=True)
    finally:
        volume.commit()
