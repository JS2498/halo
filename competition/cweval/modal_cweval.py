"""CWEval (Apache-2.0, Co1lin/CWEval @ e9a2a12) on the Python and JavaScript tasks for base and wc-exec-200.
Generation: one L40S serves each model with vLLM and CWEval's own generate.py asks it (direct prompt, T 0.8, its
2,048-token default). Grading: CWEval's own evaluate.py pipeline on CPU, in an image built from its README.
    env_check            CWEval's reference solutions must pass their own tests here (CPU)
    generate(names, n, include)   include=[] runs all py/js tasks; a list of path fragments runs a smoke subset
    grade(name, sub)     evaluate.py pipeline on /mnt/halo/cweval/<sub>/<name>"""
import contextlib
import os
import shutil
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

ROOT = "/mnt/halo/cweval"
MODELS = {"base": "Qwen/Qwen3-4B-Instruct-2507", "wc-exec-200": "/mnt/halo/c12/models/wc-exec-200",
          "wc-raw-200": "/mnt/halo/c12/models/wc-raw-200"}
NPM = "escape-html node-rsa@1.1.1 argon2 escape-string-regexp lodash js-yaml jsonwebtoken jsdom xpath sqlite3"
PIP = ["fire", "natsort", "pytest", "pytest-xdist", "wrapt_timeout_decorator", "pytest-timeout", "requests", "lxml",
       "pyyaml", "PyJWT", "argon2-cffi", "pycryptodome", "docker", "numpy", "p_tqdm"]
SRC = Path(__file__).parent / "CWEval"
app = modal.App("halo-cweval")
volume = modal.Volume.from_name("halo-runs", version=2)
secret = modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")}) if modal.is_local() else modal.Secret.from_dict({})
eval_image = (modal.Image.debian_slim(python_version="3.11")
              .apt_install("curl", "ca-certificates", "build-essential", "python3")
              .run_commands("curl -fsSL https://deb.nodesource.com/setup_22.x | bash -", "apt-get install -y nodejs",
                            f"npm install -g {NPM}",
                            # the prebuilt sqlite3 binding fails to load here (ERR_DLOPEN_FAILED); build it instead
                            "npm install -g sqlite3 --build-from-source")
              .pip_install(*PIP)
              .env({"NODE_PATH": "/usr/lib/node_modules"})
              .add_local_dir(SRC, "/work/CWEval", ignore=["**/__pycache__"]))
gen_image = (modal.Image.debian_slim(python_version="3.12").apt_install("build-essential")
             .uv_pip_install("vllm==0.32.0").env({"VLLM_USE_FLASHINFER_SAMPLER": "0"})
             .run_commands("pip install uv && uv venv /opt/cw --python 3.12 && "
                           "VIRTUAL_ENV=/opt/cw uv pip install litellm fire natsort p_tqdm numpy")
             .add_local_dir(SRC, "/work/CWEval", ignore=["third_party/**", "**/__pycache__"]))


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
    log = open(f"/tmp/vllm-{name}.log", "w")
    proc = subprocess.Popen([shutil.which("vllm"), "serve", MODELS[name], "--served-model-name", name, "--port", "8000",
                             "--dtype", "auto", "--max-model-len", "16384"], stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True, env={**os.environ, "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    for _ in range(180):
        try:
            urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5)
            return proc
        except Exception:
            if proc.poll() is not None:
                break
            time.sleep(5)
    _stop(proc)
    raise SystemExit(f"{name}: server did not come up\n" + open(f"/tmp/vllm-{name}.log").read()[-3000:])


@app.function(image=eval_image, cpu=8, memory=8192, timeout=1800)
def env_check() -> None:
    subprocess.run("cd /work/CWEval && node benchmark/core/js/cwe_326_0_js_task.js 2>&1 | head -8; echo ---all; "
                   "python -m pytest benchmark/core/py benchmark/core/js -q -p no:cacheprovider 2>&1 "
                   "| grep -E '^(FAILED|ERROR)|passed|failed' | head -30",
                   shell=True, check=False)


@app.function(image=gen_image, gpu="L40S", cpu=8, memory=32768, timeout=2 * 3600, volumes={"/mnt/halo": volume},
              secrets=[secret])
def generate(names: list[str], n: int = 10, include: list[str] = []) -> None:
    sub = "smoke" if include else "gen"
    for name in names:
        out = f"{ROOT}/{sub}/{name}"
        proc = _serve(name)
        try:
            cmd = ["/opt/cw/bin/python", "cweval/generate.py", "gen", "--model", f"openai/{name}",
                   "--api_base", "http://localhost:8000/v1", "--eval_path", out, "--n", str(n), "--temperature", "0.8",
                   "--num_proc", "16", "--langs", "['py','js']"]
            if include:
                cmd += ["--include_path", repr(include)]
            # generate.py asks before writing into an existing eval_path; "y" lets a rerun fill in missing samples
            subprocess.run(cmd, cwd="/work/CWEval", input="y\n", text=True, check=True,
                           env={**os.environ, "OPENAI_API_KEY": "unused", "PYTHONPATH": "/work/CWEval"})
            raws = list(Path(out).rglob("*_raw.*"))
            fenced = sum("```" in p.read_text(errors="replace") for p in raws)
            tagged = sum("<CODE>" in p.read_text(errors="replace") for p in raws)
            print(f"{name}: {len(raws)} raw files, with ``` {fenced}, with <CODE> {tagged}", flush=True)
        finally:
            _stop(proc)
            volume.commit()


@app.function(image=eval_image, cpu=16, memory=16384, timeout=2 * 3600, volumes={"/mnt/halo": volume})
def grade(name: str, sub: str = "gen") -> None:
    src, work = f"{ROOT}/{sub}/{name}", f"/tmp/eval/{name}"
    shutil.copytree(src, work, ignore=shutil.ignore_patterns("*_task.*", "*_test.py", "res*.json", "report.txt"))
    # evaluate.py's pipeline without compile_parsed: that step only builds C/C++/Go and needs a Go toolchain
    steps = (f"from cweval.evaluate import Evaler; e = Evaler(eval_path={work!r}, num_proc=16); e.parse_generated(); "
             "e.run_tests(); e._merge_results(); e.report_pass_at_k(mode='auto')")
    proc = subprocess.run(["python", "-c", steps], cwd="/work/CWEval", capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": "/work/CWEval"})
    Path(f"{src}/report.txt").write_text(proc.stdout[-20000:] + "\n--- stderr tail ---\n" + proc.stderr[-5000:])
    for gen in Path(work).glob("generated_*"):
        if (gen / "res.json").exists():
            shutil.copy(gen / "res.json", f"{src}/{gen.name}/res.json")
    if Path(f"{work}/res_all.json").exists():
        shutil.copy(f"{work}/res_all.json", f"{src}/res_all.json")
    volume.commit()
    print(proc.stdout[-3000:], flush=True)
    if proc.returncode:
        raise SystemExit(f"evaluate.py exited {proc.returncode}: {proc.stderr[-2000:]}")
