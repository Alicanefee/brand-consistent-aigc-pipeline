#!/usr/bin/env bash
# The real service on one GPU: Redis, the API and a worker with real models. The first worker is
# killed in the middle of a job; a second one must finish everything. Needs redis-server.
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS=${JOBS:-3}
secret() { python -c "import secrets; print(secrets.token_hex(24))"; }
export SUBMIT_KEY=$(secret) APPROVE_KEY=$(secret) REDIS_URL=redis://127.0.0.1:6399/0 AIGC_JSON_LOGS=1 AIGC_LEASE_S=60
# SDXL moves between GPU and main memory; without this, freed memory is not given back
export MALLOC_MMAP_THRESHOLD_=65536
work=$(mktemp -d)
redis-server --port 6399 --bind 127.0.0.1 --dir "$work" >"$work/redis.log" & trap 'kill $(jobs -p) 2>/dev/null || true' EXIT
sleep 2
AIGC_BACKEND=none AIGC_API_KEYS="tester:submit:$SUBMIT_KEY,test-approver:approve:$APPROVE_KEY" \
  uvicorn aigc.api:app --port 8765 >"$work/api.log" 2>&1 &
sleep 10

AIGC_BACKEND=diffusers python -m aigc.worker >"$work/w1.log" 2>&1 & first=$!
for _ in $(seq 600); do grep -q "worker ready" "$work/w1.log" && break; sleep 1; done
grep -q "worker ready" "$work/w1.log" || { tail -20 "$work/w1.log"; exit 1; }
echo "worker 1 ready"
python scripts/service_test.py --url http://127.0.0.1:8765 --jobs "$JOBS" --timeout 1800 --any-end --backend diffusers:sdxl & test=$!
sleep 20
kill -9 $first && echo "worker 1 killed in the middle of a job"
# started again whenever it dies, as Docker and Kubernetes do
( for n in 2 3 4; do
    AIGC_BACKEND=diffusers python -m aigc.worker >"$work/w$n.log" 2>&1 && break
    echo "worker $n died with code $?"
  done ) & keeper=$!
( while sleep 3; do ps -o rss= -C python3,python | sort -n | tail -1; done >"$work/rss.log" ) &
code=0; wait $test || code=$?
echo "highest worker memory, GiB: $(sort -n "$work/rss.log" | tail -1 | awk '{print $1/1048576}')"
grep -h "job finished" "$work"/w*.log | cut -c1-400 || true
kill $keeper 2>/dev/null; pkill -f aigc.worker || true
exit $code
