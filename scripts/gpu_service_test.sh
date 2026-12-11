#!/usr/bin/env bash
# The real service on one GPU: Redis, the API and a worker with real models. The first worker is
# killed in the middle of a job; a second one must finish everything. Needs redis-server.
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS=${JOBS:-3}
secret() { python -c "import secrets; print(secrets.token_hex(24))"; }
export SUBMIT_KEY=$(secret) APPROVE_KEY=$(secret) REDIS_URL=redis://127.0.0.1:6399/0 AIGC_JSON_LOGS=1 AIGC_LEASE_S=60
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
AIGC_BACKEND=diffusers python -m aigc.worker >"$work/w2.log" 2>&1 &
wait $test
echo "worker 2:" && grep -h "job finished\|lease\|failed" "$work/w2.log"
