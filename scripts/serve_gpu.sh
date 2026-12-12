#!/usr/bin/env bash
# Runs the service on a GPU machine and keeps it running: Redis, the API on 0.0.0.0:8000, one worker per GPU.
# A worker that dies is started again. API and workers share run folders in $AIGC_DATA. Used on a RunPod pod (expose HTTP port 8000).
#   AIGC_API_KEYS="me:approve:<key>,bot:submit:<key>" GPUS="0 1" bash scripts/serve_gpu.sh start
#   bash scripts/serve_gpu.sh add-worker 1      # one more worker, on GPU 1
#   bash scripts/serve_gpu.sh stop
set -euo pipefail
cd "$(dirname "$0")/.."
data=${AIGC_DATA:-/workspace/aigc}; mkdir -p "$data/logs"
export REDIS_URL=redis://127.0.0.1:6379/0 AIGC_JSON_LOGS=1 AIGC_LEASE_S=${AIGC_LEASE_S:-120} MALLOC_MMAP_THRESHOLD_=65536

worker() {  # $1 = GPU: started again whenever it exits
  (cd "$data" && nohup bash -c "while true; do CUDA_VISIBLE_DEVICES=$1 AIGC_BACKEND=diffusers python -m aigc.worker; echo restart; sleep 3; done" \
    >>"$data/logs/worker$1.log" 2>&1 &)
}

case "${1:-start}" in
  start)
    : "${AIGC_API_KEYS:?set AIGC_API_KEYS}"
    command -v redis-server >/dev/null || { apt-get update -qq && apt-get install -y -qq redis-server >/dev/null; }
    redis-server --port 6379 --bind 127.0.0.1 --appendonly yes --dir "$data" --daemonize yes --logfile "$data/logs/redis.log"
    (cd "$data" && AIGC_BACKEND=none AIGC_REQUIRE_KEYS=1 nohup uvicorn aigc.api:app --host 0.0.0.0 --port 8000 \
      >>"$data/logs/api.log" 2>&1 &)
    for g in ${GPUS:-0}; do worker "$g"; done
    sleep 5; curl -fsS http://127.0.0.1:8000/readyz && echo " service up"
    ;;
  add-worker) worker "${2:?GPU number}" ;;
  stop) pkill -f "aigc.worker" || true; pkill -f "while true; do CUDA" || true; pkill -f "uvicorn aigc.api" || true
        redis-cli shutdown nosave 2>/dev/null || true ;;
esac
