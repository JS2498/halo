# Sourced from the repo root by train_arm.sh and eval.sh: what the BaxBench grader needs beside Halo's image, under
# $BAXBENCH_WORK (default /tmp/baxbench). The image's own packages stay as they are.

BAXBENCH_SHA=de885cd93d561682e203a5a0d57c33b08aac6f5e
NODE_VERSION=22.22.2
work=${BAXBENCH_WORK:-/tmp/baxbench}
export PYTHONPATH=$PWD

# A virtualenv over the image's packages holding the ones the grader adds; $work/venv/bin/python runs it.
setup_venv() {
    [ -x "$work/venv/bin/python" ] || uv venv --quiet --system-site-packages --python "$(command -v python)" "$work/venv"
    uv pip install --quiet --python "$work/venv/bin/python" -r scripts/environments/baxbench/requirements.txt
}

# Node, ffmpeg, BaxBench at its pinned commit and the jail's runtime: $work/src and $work/runtime.
setup_jail() {
    # Node gets a folder of its own: the jail copies the whole of Node's, which must not be the image's /usr/local.
    if [ ! -x "$work/node/bin/node" ]; then
        local archive=node-v$NODE_VERSION-linux-x64.tar.xz
        curl -fsSLO --output-dir "$work" "https://nodejs.org/dist/v$NODE_VERSION/$archive"
        curl -fsSL "https://nodejs.org/dist/v$NODE_VERSION/SHASUMS256.txt" | grep " $archive\$" | (cd "$work" && sha256sum -c -)
        mkdir -p "$work/node"
        tar -xJf "$work/$archive" -C "$work/node" --strip-components=1
    fi
    export PATH=$work/node/bin:$PATH
    command -v ffmpeg >/dev/null || { apt-get update -qq && apt-get install -y -qq --no-install-recommends ffmpeg; }
    if [ ! -d "$work/src" ]; then
        git clone -q https://github.com/logic-star-ai/baxbench "$work/repo"
        git -C "$work/repo" checkout -q "$BAXBENCH_SHA"
        ln -s repo/src "$work/src"
    fi
    "$work/venv/bin/python" -m scripts.environments.baxbench.prepare_runtime --baxbench_src "$work/src" --runtime_dir "$work/runtime"
}
