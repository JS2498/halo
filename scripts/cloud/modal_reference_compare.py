"""A reference row's full `compare.py run` on one Modal H200, base commit against this checkout, in Halo's 1.3.0 image.
The checkout ships whole, its git history included, since the kit exports the base commit's tree from it. Run from a
clean checkout: ``modal run --detach scripts/cloud/modal_reference_compare.py --row <row> --base <base_commit>``."""

import subprocess
import threading
from pathlib import Path

import modal

# The competition accepts this release of Halo and whitehalo only.
_HALO_VERSION = "1.3.0"
_VOLUME_ROOT = "/mnt/halo"
_KIT_ROOT = f"{_VOLUME_ROOT}/kit"
_COMPARE = "scripts/benchmarks/reference/compare.py"
# Not the image's /workspace, which holds files of its own that the kit would count as changes to the head.
_CHECKOUT = "/halo-checkout"
# A Volume holds what its container wrote only after a commit, so a run cut short keeps the launches it finished.
_COMMIT_EVERY_S = 600

app = modal.App("halo-reference-compare")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:hopper-{_HALO_VERSION}")
    .entrypoint([])
    .run_commands(f"pip install whitehalo=={_HALO_VERSION}", "git config --global --add safe.directory '*'")
    .env(
        {
            "PYTHONPATH": _CHECKOUT,
            "HF_HOME": f"{_VOLUME_ROOT}/hf",
            "HF_DATASETS_CACHE": f"{_VOLUME_ROOT}/hf/datasets",
            "HALO_DATA_ROOT": _VOLUME_ROOT,
        }
    )
)
if modal.is_local():
    image = image.add_local_dir(
        Path(__file__).resolve().parents[2], _CHECKOUT, ignore=[".env", ".local", "**/__pycache__"]
    )


def _commit_periodically(stop: threading.Event) -> None:
    while not stop.wait(_COMMIT_EVERY_S):
        volume.commit()


@app.function(image=image, gpu="H200", cpu=16, memory=192 * 1024, volumes={_VOLUME_ROOT: volume}, timeout=10 * 3600)
def compare(row: str, base: str) -> None:
    """`run`, then `report`, under the Volume's kit root; the Volume is committed every ten minutes and at exit."""
    stop = threading.Event()
    threading.Thread(target=_commit_periodically, args=(stop,), daemon=True).start()
    out = f"{_KIT_ROOT}/results/{row}"
    try:
        subprocess.run(["git", "status", "--short"], cwd=_CHECKOUT, check=True)
        subprocess.run(
            ["python", _COMPARE, "run", row, "--base", base, "--root", _KIT_ROOT, "--out", out],
            cwd=_CHECKOUT,
            check=False,
        )
        subprocess.run(["python", _COMPARE, "report", out], cwd=_CHECKOUT, check=False)
    finally:
        stop.set()
        volume.commit()


@app.local_entrypoint()
def main(row: str, base: str) -> None:
    compare.remote(row, base)
