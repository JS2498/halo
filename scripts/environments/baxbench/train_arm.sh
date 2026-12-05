#!/usr/bin/env bash
# Trains one arm in Halo's training container: sets up the BaxBench grader, starts the reward server and runs online
# GRPO against it. Run from the repo root, with a vLLM server already serving the model and WHITECIRCLE_API_KEY set.
#
#   scripts/environments/baxbench/train_arm.sh <wc-raw|wc-blind|wc-exec> <policy_terms.yaml> <log_dir> [training flags]
#
# Training flags go to the trainer, e.g. --seed=1 --vllm_server_host=<host> --output_dir=<dir>.
set -euo pipefail

BAXBENCH_SHA=de885cd93d561682e203a5a0d57c33b08aac6f5e
NODE_VERSION=22.22.2
PORT=8300

[ $# -ge 3 ] || { sed -n '2,8p' "$0"; exit 2; }
arm=$1 terms=$2 log_dir=$3
shift 3
case $arm in
    wc-raw) config=wc server_flags=() ;;
    wc-blind) config=wc server_flags=(--blind) ;;
    wc-exec) config=wc-exec server_flags=() ;;
    *) echo "unknown arm '$arm': wc-raw, wc-blind or wc-exec" >&2; exit 2 ;;
esac
: "${WHITECIRCLE_API_KEY:?set WHITECIRCLE_API_KEY}"
mkdir -p "$log_dir"
work=${BAXBENCH_WORK:-/tmp/baxbench}
export PYTHONPATH=$PWD

# The grader's packages go in a virtualenv over the image's, so they change nothing the trainer imports.
[ -x "$work/venv/bin/python" ] || uv venv --quiet --system-site-packages --python "$(command -v python)" "$work/venv"
uv pip install --quiet --python "$work/venv/bin/python" -r scripts/environments/baxbench/requirements.txt

if [ "$arm" = wc-exec ]; then
    if ! command -v node >/dev/null; then
        archive=node-v$NODE_VERSION-linux-x64.tar.xz
        curl -fsSLO --output-dir "$work" "https://nodejs.org/dist/v$NODE_VERSION/$archive"
        curl -fsSL "https://nodejs.org/dist/v$NODE_VERSION/SHASUMS256.txt" | grep " $archive\$" | (cd "$work" && sha256sum -c -)
        tar -xJf "$work/$archive" -C /usr/local --strip-components=1
    fi
    command -v ffmpeg >/dev/null || { apt-get update -qq && apt-get install -y -qq --no-install-recommends ffmpeg; }
    if [ ! -d "$work/src" ]; then
        git clone -q https://github.com/logic-star-ai/baxbench "$work/repo"
        git -C "$work/repo" checkout -q "$BAXBENCH_SHA"
        ln -s repo/src "$work/src"
    fi
    "$work/venv/bin/python" -m scripts.environments.baxbench.prepare_runtime --baxbench_src "$work/src" --runtime_dir "$work/runtime"
    server_flags+=(--baxbench_src "$work/src" --runtime_dir "$work/runtime")
fi

python scripts/before_training/prepare_baxbench_prompts.py --output-dir data/baxbench --languages python javascript

"$work/venv/bin/python" -m scripts.environments.baxbench.reward_server --policy_terms "$terms" \
    --log_file "$log_dir/grades.jsonl" --port "$PORT" "${server_flags[@]}" >"$log_dir/reward_server.log" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true' EXIT
until grep -q "serving on" "$log_dir/reward_server.log"; do
    kill -0 "$server" 2>/dev/null || { tail -30 "$log_dir/reward_server.log" >&2; echo "reward server failed to start" >&2; exit 1; }
    sleep 5
done

python scripts/training/grpo/online.py "examples/grpo/online/whitecircle/qwen3-4b-baxbench-$config.yaml" "$@"
