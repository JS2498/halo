"""Modal jobs for Inkling-2-Mini on one H200 with this checkout mounted over the image's Halo: the one-GPU LoRA
recipe and the ot-lite eval. Run from the checkout: ``modal run scripts/cloud/modal_inkling2_mini.py::train``."""

import subprocess
from pathlib import Path

import modal

# The competition accepts this release of Halo and whitehalo only.
_HALO_VERSION = "1.3.0"
_VOLUME_ROOT = "/mnt/halo"
_RECIPE = "examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml"
_EVAL_SCRIPT = "scripts/inference/eval_ot_lite.py"
_PROBE_SCRIPT = "scripts/inference/probe_reasoning_length.py"
# Runs while the image builds, so a wrong version fails before any GPU is billed.
_VERSION_CHECK = (
    "from importlib.metadata import version; found = (version('halo'), version('whitehalo')); "
    f"assert found == ('{_HALO_VERSION}', '{_HALO_VERSION}'), f'halo, whitehalo = {{found}}'; print(found)"
)

app = modal.App("halo-inkling2-mini")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:hopper-{_HALO_VERSION}")
    .entrypoint([])
    .run_commands(f"pip install whitehalo=={_HALO_VERSION}", f'python -c "{_VERSION_CHECK}"')
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{_VOLUME_ROOT}/hf",
            "HF_DATASETS_CACHE": f"{_VOLUME_ROOT}/hf/datasets",
            "TMPDIR": "/tmp",
            "HALO_DATA_ROOT": _VOLUME_ROOT,
        }
    )
)
if modal.is_local():
    _checkout = Path(__file__).resolve().parents[2]
    for _folder in ("halo", "scripts", "examples"):
        image = image.add_local_dir(_checkout / _folder, f"/workspace/{_folder}", ignore=["**/__pycache__"])


def _run(command: list[str]) -> None:
    """Run in the mounted checkout, committing the Volume even when the command fails."""
    try:
        subprocess.run(command, cwd="/workspace", check=True)
    finally:
        volume.commit()


@app.function(image=image, cpu=4, memory=16 * 1024, volumes={_VOLUME_ROOT: volume}, timeout=3600)
def fetch() -> None:
    """Download on CPU, so no GPU is billed for it."""
    _run(["python", _EVAL_SCRIPT, "--fetch_only"])


@app.function(image=image, gpu="H200", cpu=8, memory=96 * 1024, volumes={_VOLUME_ROOT: volume}, timeout=75 * 60)
def run_sft(steps: int) -> None:
    _run(
        [
            "python",
            "scripts/training/sft.py",
            _RECIPE,
            f"--output_dir={_VOLUME_ROOT}/checkpoints/inkling2-mini-lora-{steps}steps",
            f"--max_steps={steps}",
            "--save_strategy=steps",
            f"--save_steps={steps}",
            "--save_only_model=true",
            "--eval_strategy=no",
            "--report_to=none",
        ]
    )


@app.function(image=image, gpu="H200", cpu=8, memory=96 * 1024, volumes={_VOLUME_ROOT: volume}, timeout=4 * 3600)
def run_eval(arguments: list[str]) -> None:
    _run(["python", _EVAL_SCRIPT, *arguments])


@app.function(image=image, gpu="H200", cpu=8, memory=96 * 1024, volumes={_VOLUME_ROOT: volume}, timeout=75 * 60)
def run_probe(arguments: list[str]) -> None:
    _run(["python", _PROBE_SCRIPT, *arguments])


@app.local_entrypoint()
def probe(name: str = "gsm8k-effort0.9") -> None:
    """Reasoning length of the base model; the function's timeout bounds the cost."""
    fetch.remote()
    run_probe.remote([f"--output_dir={_VOLUME_ROOT}/probe/{name}"])


@app.local_entrypoint()
def probe_hard() -> None:
    """MATH-500 level 4 and 5, 30 problems with 4 samples each, at reasoning effort 0.9 and 0.2, one H200 per effort."""
    fetch.remote()
    jobs = [
        run_probe.spawn(
            [
                f"--output_dir={_VOLUME_ROOT}/probe/math500-hard-effort{effort}",
                "--problem_set=math500-hard",
                f"--reasoning_effort={effort}",
                "--greedy_prompts=0",
                "--sampled_prompts=30",
                "--samples=4",
                "--batch_size=40",
                "--max_new_tokens=8192",
            ]
        )
        for effort in (0.9, 0.2)
    ]
    for job in jobs:
        job.get()


@app.local_entrypoint()
def train(steps: int = 20) -> None:
    fetch.remote()
    run_sft.remote(steps)


@app.local_entrypoint()
def evaluate(num_passes: int = 3, limit: int = 0, batch_size: int = 8, adapter_dir: str = "") -> None:
    """``limit`` 0 scores every item; ``adapter_dir`` is a path on the Volume, under /mnt/halo."""
    name = f"passes{num_passes}-{'adapter' if adapter_dir else 'base'}-limit{limit}-batch{batch_size}"
    arguments = [
        f"--output_dir={_VOLUME_ROOT}/eval/{name}",
        f"--num_passes={num_passes}",
        f"--batch_size={batch_size}",
    ]
    if limit:
        arguments.append(f"--limit={limit}")
    if adapter_dir:
        arguments.append(f"--adapter_dir={adapter_dir}")
    fetch.remote()
    run_eval.remote(arguments)
