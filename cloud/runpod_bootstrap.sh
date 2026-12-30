#!/usr/bin/env bash
# Sets up a freshly rented GPU pod (RunPod, or any Ubuntu machine with root access, one NVIDIA GPU and a driver of the 580
# series or newer) and runs the same suite as everywhere else. It is for a consumer card such as the RTX 4090, which Modal
# does not offer. This script has not been run yet: treat the first use as a test of it.
#
# On the pod, in a terminal:
#     git clone https://github.com/Raghavan1988/two-pass-cauchy-schwarz-search tpc && cd tpc
#     bash cloud/runpod_bootstrap.sh                       # smoke tier with Qwen3-0.6B
#     TIER=full MODEL=Qwen/Qwen3-4B E2E=1 bash cloud/runpod_bootstrap.sh
#
# Results land in results/ on the pod: copy them back (runpodctl send, scp or git) before you stop the pod, and stop the
# pod when you are done: a pod is billed for as long as it exists, running or not (storage).
set -euo pipefail

TIER="${TIER:-smoke}"
MODEL="${MODEL:-Qwen/Qwen3-0.6B}"
E2E="${E2E:-0}"
cd "$(dirname "$0")/.."

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)"
if [ "${driver}" -lt 580 ]; then
    echo "NVIDIA driver ${driver} is older than 580: the pinned torch build (CUDA 13) will not see the GPU. Choose a newer pod image." >&2
    exit 1
fi

command -v cc >/dev/null || { apt-get update -qq && apt-get install -y -qq build-essential; }       # Triton compiles a launcher
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.lock
export TPC_PLATFORM="${TPC_PLATFORM:-runpod}"
export HF_HOME="${HF_HOME:-/workspace/hf}"                            # RunPod keeps /workspace across restarts of a pod

args=(--tier "${TIER}" --model "${MODEL}")
[ "${E2E}" = "1" ] && args+=(--e2e)
.venv/bin/python -m tpc.bench.suite "${args[@]}"
echo "done: results are in $(pwd)/results. Copy them off the pod, then stop it."
