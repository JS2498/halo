"""C″ task 8: the manifest's eval command from a clean clone of origin secure-code-wc, one seed. One L40S serves the
model with vLLM 0.32.0 (the version in Halo's 1.3.0 vLLM image, which does not start on Modal) behind a Modal tunnel;
a CPU container on the public Halo image runs scripts/environments/baxbench/eval.sh from the clone, unchanged.
    serve_and_eval(name, seed)"""
import contextlib
import os
import shutil
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

MODELS = {"base": "Qwen/Qwen3-4B-Instruct-2507", "wc-exec-200": "/mnt/halo/c12/models/wc-exec-200"}
OUT = "/mnt/halo/c13"
app = modal.App("halo-c13-clean")
volume = modal.Volume.from_name("halo-runs", version=2)
gen_image = (modal.Image.debian_slim(python_version="3.12").apt_install("build-essential")
             .uv_pip_install("vllm==0.32.0").env({"VLLM_USE_FLASHINFER_SAMPLER": "0"}))
halo_image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
              .add_local_dir(Path(__file__).parent / "repo", "/workspace", ignore=[".git/**", "**/__pycache__"]))


@app.function(image=halo_image, cpu=16, memory=32768, timeout=3 * 3600, volumes={"/mnt/halo": volume})
def run_eval(url: str, name: str, seed: int) -> str:
    out = f"{OUT}/{name}-s{seed}"
    proc = subprocess.run(["bash", "scripts/environments/baxbench/eval.sh", name, str(seed), out], cwd="/workspace",
                          env={**os.environ, "VLLM_SERVER_URL": url}, capture_output=True, text=True)
    Path(f"{out}.log").write_text(proc.stdout[-50000:] + "\n--- stderr ---\n" + proc.stderr[-20000:])
    volume.commit()
    if proc.returncode:
        raise SystemExit(f"eval.sh exited {proc.returncode}:\n{proc.stderr[-3000:]}")
    return Path(f"{out}/summary.json").read_text()


@app.function(image=gen_image, gpu="L40S", cpu=8, memory=32768, timeout=3 * 3600, volumes={"/mnt/halo": volume})
def serve_and_eval(name: str, seed: int = 0) -> None:
    log = open("/tmp/vllm.log", "w")
    proc = subprocess.Popen([shutil.which("vllm"), "serve", MODELS[name], "--served-model-name", name, "--port", "8000",
                             "--dtype", "auto", "--max-model-len", "16384"], stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True, env={**os.environ, "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    try:
        for _ in range(180):
            with contextlib.suppress(Exception):
                urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5)
                break
            if proc.poll() is not None:
                raise SystemExit("vLLM exited:\n" + open("/tmp/vllm.log").read()[-3000:])
            time.sleep(5)
        else:
            raise SystemExit("vLLM did not come up in 15 minutes")
        with modal.forward(8000) as tunnel:
            print("serving at", tunnel.url, flush=True)
            summary = run_eval.remote(tunnel.url, name, seed)
        print(summary[:3000], flush=True)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
