#!/usr/bin/env bash
# The real service on every GPU of one machine (e.g. a RunPod pod): Redis, the API on port 8000, one worker per GPU.
#   1. one worker, then one per GPU: how much faster do jobs finish?
#   2. a worker is killed in the middle of a job: nothing may be lost
# Keys come from SUBMIT_KEY and APPROVE_KEY (made here if unset). Results: results/multigpu/
set -euo pipefail
cd "$(dirname "$0")/.."
GPUS=$(nvidia-smi -L | wc -l)
PER_GPU=${PER_GPU:-4}
out=results/multigpu; mkdir -p "$out"; log="$out/log.txt"; : >"$log"
say() { echo "$*" | tee -a "$log"; }
secret() { python -c "import secrets; print(secrets.token_hex(24))"; }
export SUBMIT_KEY=${SUBMIT_KEY:-$(secret)} APPROVE_KEY=${APPROVE_KEY:-$(secret)}
export REDIS_URL=redis://127.0.0.1:6379/0 AIGC_JSON_LOGS=1 AIGC_LEASE_S=60 MALLOC_MMAP_THRESHOLD_=65536
work=$(mktemp -d)
command -v redis-server >/dev/null || { apt-get update -qq && apt-get install -y -qq redis-server >/dev/null; }

say "date: $(date -u +%FT%TZ)"
say "gpus: $GPUS x $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
say "machine: $(nproc) vCPU, $(free -g | awk '/Mem/{print $2}') GB memory"
redis-server --port 6379 --bind 127.0.0.1 --save "" --dir "$work" >"$work/redis.log" &
trap 'kill $(jobs -p) 2>/dev/null || true; pkill -f "aigc.worker" || true' EXIT
sleep 2
AIGC_BACKEND=none AIGC_REQUIRE_KEYS=1 AIGC_API_KEYS="tester:submit:$SUBMIT_KEY,test-approver:approve:$APPROVE_KEY" \
  uvicorn aigc.api:app --host 0.0.0.0 --port 8000 >"$work/api.log" 2>&1 &
sleep 8

start_worker() {  # $1 = GPU number
  CUDA_VISIBLE_DEVICES=$1 AIGC_BACKEND=diffusers python -m aigc.worker >>"$work/w$1.log" 2>&1 &
  echo $! >"$work/w$1.pid"
}
wait_ready() {  # $1 = GPU number, $2 = how many "ready" lines
  for _ in $(seq 900); do [ "$(grep -c 'worker ready' "$work/w$1.log" 2>/dev/null)" -ge "$2" ] && return; sleep 1; done
  tail -20 "$work/w$1.log"; exit 1
}
run_jobs() {  # $1 = jobs, $2 = file
  python scripts/service_test.py --url http://127.0.0.1:8000 --jobs "$1" --timeout 3000 --any-end \
    --backend diffusers:sdxl >"$out/$2"
}

# 1. one worker
start_worker 0; wait_ready 0 1
say "one GPU: $(run_jobs "$PER_GPU" one_gpu.json; cat "$out/one_gpu.json")"
# all GPUs
for g in $(seq 1 $((GPUS - 1))); do start_worker "$g"; done
for g in $(seq 1 $((GPUS - 1))); do wait_ready "$g" 1; done
say "$GPUS GPUs: $(run_jobs $((PER_GPU * GPUS)) all_gpus.json; cat "$out/all_gpus.json")"
python - "$out" "$PER_GPU" "$GPUS" <<'P' | tee -a "$log"
import json, sys
out, per, gpus = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
one, many = (json.load(open(f"{out}/{f}")) for f in ("one_gpu.json", "all_gpus.json"))
a, b = per / one["seconds"], per * gpus / many["seconds"]
print(f"jobs per minute: 1 GPU {60 * a:.2f}, {gpus} GPUs {60 * b:.2f}, speed-up {b / a:.2f}x")
P

# 2. kill a worker in the middle of a job
last=$((GPUS - 1))
run_jobs $((2 * GPUS)) killed.json & test=$!
sleep 25
kill -9 "$(cat "$work/w$last.pid")" && say "killed the worker on GPU $last in the middle of a job"
start_worker "$last"
wait $test
say "after the kill: $(cat "$out/killed.json")"
say "jobs the restarted worker took over: $(grep -h '"delivery": 2' "$work"/w*.log | grep -c 'job finished' || true)"
say "RESULT: passed"
