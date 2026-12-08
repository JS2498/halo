"""ft-inkling A: LoRA SFT of Inkling-2-Mini on 500 of its own effort-0.2 replies, then greedy effort-0.2 evals (2,048 new
tokens, batch 75, the G3c protocol): trained on SimpleQA-300 and NQ-300, base on NQ-300 (base SimpleQA-300 is G3c).
One H200, one call; a rerun skips training when the adapter exists and any eval file that already holds 300 rows.
Run from ~/halo-data/wt-work with modal_spawn.sh."""

import subprocess
import threading
from pathlib import Path

import modal

ROOT = "/mnt/halo"
OUT = f"{ROOT}/ftA/sft"
RUN = f"{OUT}/run1"
app = modal.App("halo-ftA-sft")
volume = modal.Volume.from_name("halo-runs", version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install whitehalo==1.3.0")
    .env({"PYTHONPATH": "/workspace", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": f"{ROOT}/hf",
          "HF_DATASETS_CACHE": f"{ROOT}/hf/datasets", "HALO_DATA_ROOT": ROOT, "TMPDIR": "/tmp"})
)
if modal.is_local():
    for folder in ("halo", "scripts", "jinja-templates"):
        if (Path.cwd() / folder).exists():
            image = image.add_local_dir(Path.cwd() / folder, f"/workspace/{folder}", ignore=["**/__pycache__"])
    here = Path(__file__).parent
    for name in ("train.jsonl", "ft-inkling-a.yaml", "gen_eval.py", "simpleqa300.jsonl", "nq300.jsonl"):
        image = image.add_local_file(here / name, f"/workspace/ftA/{name}")


def _commit_every(stop: threading.Event) -> None:
    while not stop.wait(300):
        volume.commit()


def _rows(path: str) -> int:
    return sum(1 for _ in open(path)) if Path(path).exists() else 0


def _adapter() -> str | None:
    """The last epoch checkpoint holding a saved adapter, or None."""
    done = [d for d in Path(RUN).glob("checkpoint-*") if (d / "adapter_model.safetensors").exists()]
    return str(max(done, key=lambda d: int(d.name.split("-")[1]))) if done else None


def _eval(name: str, prompts: str, adapter: str | None) -> None:
    out = f"{OUT}/eval-{name}.jsonl"
    if _rows(out) >= 300:
        print(f"skip {name}: done", flush=True)
        return
    Path(out).unlink(missing_ok=True)  # gen_eval appends; a partial file would duplicate rows
    cmd = ["python", "/workspace/ftA/gen_eval.py", f"--prompts=/workspace/ftA/{prompts}", f"--out={out}",
           "--batch_size=75", "--max_new_tokens=2048", "--reasoning_effort=0.2"]
    subprocess.run(cmd + ([f"--adapter_dir={adapter}"] if adapter else []), cwd="/workspace", check=True)
    volume.commit()


@app.function(image=image, gpu="H200", cpu=8, memory=128 * 1024, volumes={ROOT: volume}, timeout=240 * 60)
def run() -> None:
    Path(OUT).mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    threading.Thread(target=_commit_every, args=(stop,), daemon=True).start()
    try:
        if _adapter() is None or not Path(f"{OUT}/train.done").exists():
            with open(f"{OUT}/train.log", "a") as log:
                subprocess.run(["python", "scripts/training/sft.py", "/workspace/ftA/ft-inkling-a.yaml"], cwd="/workspace",
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            Path(f"{OUT}/train.done").write_text(str(_adapter()))
            volume.commit()
        adapter = _adapter()
        print(f"adapter: {adapter}", flush=True)
        subprocess.run(["ls", "-la", adapter], check=False)
        _eval("trained-simpleqa300", "simpleqa300.jsonl", adapter)
        _eval("trained-nq300", "nq300.jsonl", adapter)
        _eval("base-nq300", "nq300.jsonl", None)
    finally:
        stop.set()
        volume.commit()
