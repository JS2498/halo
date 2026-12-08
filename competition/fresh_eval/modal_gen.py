"""C12 step 2: wc-exec-200 and wc-raw-200 copied from the bucket to the Volume (CPU), then one L40S serves each model in
turn with Halo's vLLM image and writes seed-0 replies for the fresh tasks. A model whose replies are complete is skipped."""
import contextlib
import json
import os
import shutil
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

ROOT = "/mnt/halo/c12"
WEIGHTS = 8044982080
MODELS = {"base": "Qwen/Qwen3-4B-Instruct-2507", "wc-exec-200": f"{ROOT}/models/wc-exec-200",
          "wc-raw-200": f"{ROOT}/models/wc-raw-200"}
BUCKET = {"wc-exec-200": "results/c6-wc-exec-s0/ckpt/checkpoint-200", "wc-raw-200": "results/c6-wc-raw-s0/ckpt/checkpoint-200"}
FILES = ("config.json", "generation_config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
         "chat_template.jinja")
app = modal.App("halo-c12-gen")
volume = modal.Volume.from_name("halo-runs", version=2)
secret = modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")}) if modal.is_local() else modal.Secret.from_dict({})
hf_image = modal.Image.debian_slim().pip_install("huggingface_hub>=1.0")
vllm_image = (modal.Image.debian_slim(python_version="3.12").apt_install("build-essential").uv_pip_install("vllm==0.32.0", "openai").env({"VLLM_USE_FLASHINFER_SAMPLER": "0"})
              .add_local_dir(Path.home() / "halo-data/c10/code/scripts", "/work/scripts", ignore=["**/__pycache__"])
              .add_local_file(Path(__file__).parent / "gen_replies.py", "/work/gen_replies.py"))


@app.function(image=hf_image, cpu=4, memory=8192, timeout=3600, volumes={"/mnt/halo": volume}, secrets=[secret])
def fetch() -> None:
    for name, path in BUCKET.items():
        dest = Path(MODELS[name])
        if (dest / "model.safetensors").exists() and (dest / "model.safetensors").stat().st_size == WEIGHTS:
            print("have", name, flush=True)
            continue
        dest.mkdir(parents=True, exist_ok=True)
        for f in FILES:
            subprocess.run(["hf", "buckets", "cp", f"hf://buckets/JS2498/halo-c2/{path}/{f}", str(dest / f)], check=True)
        size = (dest / "model.safetensors").stat().st_size
        assert size == WEIGHTS, f"{name}: model.safetensors is {size} bytes, expected {WEIGHTS}"
        volume.commit()
        print("fetched", name, size, flush=True)


def _stop(proc: subprocess.Popen) -> None:
    """Kills the server's whole process group (its EngineCore child holds the GPU), then waits for the memory."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()
    for _ in range(60):
        used = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True).stdout.split()[0])
        if used < 2000:
            return
        time.sleep(2)
    raise SystemExit(f"GPU still holds {used} MiB after the server was killed")


def _serve(name: str) -> subprocess.Popen:
    proc = subprocess.Popen([shutil.which("vllm"), "serve", MODELS[name], "--served-model-name", name, "--port", "8000", "--dtype", "auto",
                             "--max-model-len", "16384"], stdout=open(f"/tmp/vllm-{name}.log", "w"), stderr=subprocess.STDOUT,
                            start_new_session=True, env={**os.environ, "VLLM_USE_FLASHINFER_SAMPLER": "0"})  # its sampling kernel JIT fails here
    for _ in range(180):
        try:
            urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5)
            return proc
        except Exception:
            if proc.poll() is not None:
                break
            time.sleep(5)
    _stop(proc)
    log = open(f"/tmp/vllm-{name}.log").read()
    Path(f"{ROOT}/vllm-{name}.log").write_text(log)
    volume.commit()
    errors = [line for line in log.splitlines() if "Error" in line or "error:" in line][:15]
    raise SystemExit(f"{name}: server did not come up; full log at {ROOT}/vllm-{name}.log\n" + "\n".join(errors))


@app.function(image=vllm_image, gpu="L40S", cpu=8, memory=32768, timeout=3 * 3600, volumes={"/mnt/halo": volume},
              secrets=[secret])
def generate(names: list[str], limit: int = 0) -> None:
    tasks = f"{ROOT}/fresh_tasks.jsonl"
    total = sum(1 for _ in open(tasks)) * 9 if not limit else limit * 9
    if limit:
        Path(f"{ROOT}/smoke").mkdir(parents=True, exist_ok=True)
        Path(f"{ROOT}/smoke/tasks.jsonl").write_text("".join(open(tasks).readlines()[:limit]))
    for name in names:
        out = Path(f"{ROOT}/eval/{name}-s0" if not limit else f"{ROOT}/smoke/{name}")
        done = sum(1 for _ in open(out / "replies.jsonl")) if (out / "replies.jsonl").exists() else 0
        if done >= total:
            print("skip", name, done, flush=True)
            continue
        proc = _serve(name)
        try:
            python = open(shutil.which("vllm")).readline()[2:].strip()  # the image's interpreter, not Modal's
            cmd = [python, "/work/gen_replies.py", "http://localhost:8000/v1", name, "0", tasks, str(out)]
            subprocess.run(cmd + ([str(limit)] if limit else []), cwd="/work", env={**os.environ, "PYTHONPATH": "/work"},
                           check=True)
        finally:
            _stop(proc)
            volume.commit()


@app.function(image=vllm_image, cpu=2, memory=4096, timeout=600)
def check() -> None:
    python = open(shutil.which("vllm")).readline()[2:].strip()
    print("vllm at", shutil.which("vllm"), "interpreter", python, flush=True)
    subprocess.run([python, "-c", "import openai, vllm; print('openai', openai.__version__, 'vllm', vllm.__version__)"],
                   check=True)
    subprocess.run([python, "-c", "import sys; sys.path.insert(0, '/work'); "
                    "from scripts.environments.baxbench.resumable_rows import run_missing; print('helpers ok')"], check=True)


@app.function(image=vllm_image, gpu="L40S", cpu=2, memory=8192, timeout=600)
def gpu_check() -> None:
    subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv"], check=False)
    subprocess.run(["python", "-c", "import torch, vllm; print('torch', torch.__version__, 'cuda', torch.version.cuda, "
                    "'available', torch.cuda.is_available(), 'vllm', vllm.__version__)"], check=False)


@app.function(image=vllm_image, cpu=2, memory=4096, timeout=600)
def src_check() -> None:
    script = ("cd /usr/local/lib/python3.12/site-packages/vllm && sed -n 100,135p v1/sample/ops/topk_topp_sampler.py; "
              "echo ----; sed -n 320,345p v1/worker/gpu/sample/sampler.py; echo ----; "
              "grep -rn 'FLASHINFER_SAMPLER\\|use_flashinfer_sampl' --include=*.py . | head -20")
    subprocess.run(["bash", "-c", script], check=False)
