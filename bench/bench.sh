#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

HG4_MODEL="${HG4_MODEL:-Santhoshsathish94/Qwen4-35B-A3B-HG4-16R-OP}"
HG4_PORT="${HG4_PORT:-8080}"
HG4_HOST="${HG4_HOST:-127.0.0.1}"
HG4_URL="${HG4_URL:-http://${HG4_HOST}:${HG4_PORT}/v1/chat/completions}"
HG4_HEALTH_URL="${HG4_HEALTH_URL:-http://${HG4_HOST}:${HG4_PORT}/health}"
HG4_CONCURRENCY="${HG4_CONCURRENCY:-1,8,32}"
HG4_MAX_TOKENS="${HG4_MAX_TOKENS:-128}"
HG4_SKIP_SERVER="${HG4_SKIP_SERVER:-0}"

TIMESTAMP="$(date -u +"%Y%m%dT%H%M%SZ")"
OUT_FILE="${SCRIPT_DIR}/results_${TIMESTAMP}.json"
WORK_DIR="${SCRIPT_DIR}/.run_${TIMESTAMP}"
mkdir -p "${WORK_DIR}"

SERVER_PID=""
VRAM_PID=""
VRAM_LOG="${WORK_DIR}/vram.log"

cleanup() {
    if [[ -n "${VRAM_PID}" ]] && kill -0 "${VRAM_PID}" 2>/dev/null; then
        kill "${VRAM_PID}" 2>/dev/null || true
        wait "${VRAM_PID}" 2>/dev/null || true
    fi
    if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
        kill "${SERVER_PID}" 2>/dev/null || true
        wait "${SERVER_PID}" 2>/dev/null || true
    fi
    rm -rf "${WORK_DIR}"
}
trap cleanup EXIT

# Collect environment metadata
GIT_COMMIT="$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || echo "unknown")"
GPU_NAME="unavailable"
DRIVER_VERSION="unavailable"
CUDA_VERSION="unavailable"

if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | xargs || echo "unavailable")"
    DRIVER_VERSION="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1 | xargs || echo "unavailable")"
    CUDA_VERSION="$(nvidia-smi | grep -oE 'CUDA Version: [0-9]+\.[0-9]+' | head -n1 | awk '{print $3}' || echo "unavailable")"
fi
if [[ "${CUDA_VERSION}" == "unavailable" ]] && command -v nvcc >/dev/null 2>&1; then
    CUDA_VERSION="$(nvcc --version | grep -oE 'release [0-9]+\.[0-9]+' | awk '{print $2}' || echo "unavailable")"
fi

start_vram_monitor() {
    : > "${VRAM_LOG}"
    if command -v nvidia-smi >/dev/null 2>&1; then
        (
            while true; do
                nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n1 >> "${VRAM_LOG}" || true
                sleep 0.25
            done
        ) &
        VRAM_PID="$!"
    fi
}

WAIT_SECS="${HG4_WAIT_SECS:-600}"

wait_for_server() {
    local retries="${WAIT_SECS}"
    local i=0
    while (( i < retries )); do
        if curl -fsS "${HG4_HEALTH_URL}" >/dev/null 2>&1; then
            return 0
        fi
        sleep 1
        i=$((i + 1))
    done
    echo "ERROR: Server at ${HG4_HEALTH_URL} did not become ready within ${retries}s." >&2
    return 1
}

start_server() {
    local mtp_flag="$1"
    if [[ "${HG4_SKIP_SERVER}" == "1" ]]; then
        return 0
    fi
    if ! command -v hg4 >/dev/null 2>&1; then
        echo "ERROR: 'hg4' CLI not found in PATH. Install with 'pip install -e .' or set HG4_SKIP_SERVER=1." >&2
        return 1
    fi
    hg4 serve "${HG4_MODEL}" --host "${HG4_HOST}" --port "${HG4_PORT}" ${mtp_flag} \
        > "${WORK_DIR}/server_${mtp_flag//--/}.log" 2>&1 &
    SERVER_PID="$!"
    wait_for_server
}

stop_server() {
    if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
        kill "${SERVER_PID}" 2>/dev/null || true
        wait "${SERVER_PID}" 2>/dev/null || true
        SERVER_PID=""
    fi
}

echo "=== HG4 Engine Benchmark (${TIMESTAMP}) ==="
echo "GPU: ${GPU_NAME} | Driver: ${DRIVER_VERSION} | CUDA: ${CUDA_VERSION} | Commit: ${GIT_COMMIT}"

start_vram_monitor

# 1. Single-stream (--mtp) + Headline Concurrency (1, 8, 32) + Prefix Cache (8k system prompt)
start_server "--mtp"

echo "[1/4] Running single-stream benchmark (--mtp)..."
python3 "${SCRIPT_DIR}/run_concurrency_bench.py" \
    --url "${HG4_URL}" \
    --model "${HG4_MODEL}" \
    --mode single-stream \
    --max-tokens "${HG4_MAX_TOKENS}" \
    --output "${WORK_DIR}/single_mtp.json"

echo "[2/4] Running concurrency sweep (${HG4_CONCURRENCY})..."
python3 "${SCRIPT_DIR}/run_concurrency_bench.py" \
    --url "${HG4_URL}" \
    --model "${HG4_MODEL}" \
    --mode concurrency \
    --concurrency "${HG4_CONCURRENCY}" \
    --max-tokens "${HG4_MAX_TOKENS}" \
    --output "${WORK_DIR}/concurrency.json"

echo "[3/4] Running cold vs. warm prefix cache benchmark (8k system prompt)..."
python3 "${SCRIPT_DIR}/run_concurrency_bench.py" \
    --url "${HG4_URL}" \
    --model "${HG4_MODEL}" \
    --mode prefix-cache \
    --system-chars 32768 \
    --warm-runs 5 \
    --output "${WORK_DIR}/prefix_cache.json"

stop_server

# 2. Single-stream (--no-mtp) comparison
if [[ "${HG4_SKIP_SERVER}" == "0" ]]; then
    echo "[4/4] Running single-stream benchmark (--no-mtp)..."
    start_server "--no-mtp"
    python3 "${SCRIPT_DIR}/run_concurrency_bench.py" \
        --url "${HG4_URL}" \
        --model "${HG4_MODEL}" \
        --mode single-stream \
        --max-tokens "${HG4_MAX_TOKENS}" \
        --output "${WORK_DIR}/single_no_mtp.json"
    stop_server
else
    echo "[4/4] Skipping separate --no-mtp server restart (HG4_SKIP_SERVER=1)."
    echo '{"skipped": true, "reason": "HG4_SKIP_SERVER=1"}' > "${WORK_DIR}/single_no_mtp.json"
fi

if [[ -n "${VRAM_PID}" ]] && kill -0 "${VRAM_PID}" 2>/dev/null; then
    kill "${VRAM_PID}" 2>/dev/null || true
    wait "${VRAM_PID}" 2>/dev/null || true
    VRAM_PID=""
fi

# Assemble final structured JSON
python3 - <<PYEOF
import json
from pathlib import Path

work = Path("${WORK_DIR}")
vram_lines = []
vram_path = work / "vram.log"
if vram_path.exists():
    for line in vram_path.read_text().splitlines():
        line = line.strip()
        if line.isdigit():
            vram_lines.append(int(line))

def load_json(name):
    p = work / name
    return json.loads(p.read_text()) if p.exists() else None

result = {
    "timestamp_utc": "${TIMESTAMP}",
    "git_commit": "${GIT_COMMIT}",
    "hardware": {
        "gpu_name": "${GPU_NAME}",
        "driver_version": "${DRIVER_VERSION}",
        "cuda_version": "${CUDA_VERSION}",
        "peak_vram_mb": max(vram_lines) if vram_lines else None,
    },
    "config": {
        "model": "${HG4_MODEL}",
        "url": "${HG4_URL}",
        "concurrency_levels": "${HG4_CONCURRENCY}",
        "max_tokens": int("${HG4_MAX_TOKENS}"),
    },
    "single_stream_mtp": load_json("single_mtp.json"),
    "single_stream_no_mtp": load_json("single_no_mtp.json"),
    "concurrency": load_json("concurrency.json"),
    "prefix_cache": load_json("prefix_cache.json"),
}

Path("${OUT_FILE}").write_text(json.dumps(result, indent=2) + "\n")
print(f"Benchmark complete -> ${OUT_FILE}")
PYEOF
