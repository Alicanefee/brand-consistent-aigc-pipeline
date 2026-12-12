#!/usr/bin/env bash
# The whole service on one Google Cloud Shell machine, with mock models (no GPU, no billing account needed):
#   1. Docker Compose: API + Redis + 3 workers; one worker is killed in the middle of a job
#   2. Kubernetes (kind) + KEDA: workers must scale 0 -> 3 -> 0 with the queue
# Run:  bash scripts/cloudshell_test.sh      Results: results/cloudshell/
set -euo pipefail
cd "$(dirname "$0")/.."
out=results/cloudshell; mkdir -p "$out"; log="$out/log.txt"; : >"$log"
say() { echo "$*" | tee -a "$log"; }
secret() { openssl rand -hex 24; }

say "date: $(date -u +%FT%TZ)"
say "machine: $(nproc) vCPU, $(free -g | awk '/Mem/{print $2}') GB memory, $(. /etc/os-release; echo "$PRETTY_NAME")"
say "docker: $(docker version --format '{{.Server.Version}}'), compose: $(docker compose version --short)"
python3 -m venv /tmp/aigc-venv && /tmp/aigc-venv/bin/pip install -q httpx
PY=/tmp/aigc-venv/bin/python

# ---- 1. Docker Compose ----
export SUBMIT_KEY=$(secret) APPROVE_KEY=$(secret)
cat >.env <<EOF
REDIS_PASSWORD=$(secret)
AIGC_API_KEYS=bot:submit:$SUBMIT_KEY,tester:approve:$APPROVE_KEY
AIGC_MOCK_DELAY_S=4
AIGC_LEASE_S=10
EOF
docker compose build -q
docker compose up -d --wait --scale worker=3
$PY scripts/service_test.py --jobs 9 --export --backend mock >"$out/compose.json" & test=$!
sleep 6
docker kill "$(docker compose ps -q worker | head -1)" >/dev/null && say "compose: killed one of 3 workers in the middle of a job"
wait $test
say "compose: $(cat "$out/compose.json")"
docker compose down -v >/dev/null 2>&1
rm .env

# ---- 2. Kubernetes + KEDA ----
command -v kind >/dev/null || { curl -sSLo /tmp/kind https://kind.sigs.k8s.io/dl/v0.33.0/kind-linux-amd64 && chmod +x /tmp/kind && sudo mv /tmp/kind /usr/local/bin/kind; }
kind delete cluster --name aigc >/dev/null 2>&1 || true
kind create cluster --name aigc --wait 120s
trap 'kind delete cluster --name aigc >/dev/null 2>&1 || true' EXIT
docker tag aigc-api aigc-api:ci
kind load docker-image aigc-api:ci --name aigc
kubectl apply --server-side -f https://github.com/kedacore/keda/releases/download/v2.18.3/keda-2.18.3.yaml >/dev/null
kubectl -n keda wait deploy --all --for=condition=Available --timeout=300s
export SUBMIT_KEY=$(secret)
kubectl create namespace aigc
kubectl -n aigc create secret generic aigc --from-literal=REDIS_PASSWORD="$(secret)" \
  --from-literal=AIGC_API_KEYS="bot:submit:$SUBMIT_KEY"
kubectl apply -k deploy/k8s/ci >/dev/null
kubectl -n aigc wait deploy/redis deploy/api --for=condition=Available --timeout=300s
replicas() { kubectl -n aigc get deploy worker -o jsonpath='{.spec.replicas}'; }
for _ in $(seq 40); do [ "$(replicas)" = 0 ] && break; sleep 3; done
say "kubernetes: workers before jobs: $(replicas)"
kubectl -n aigc port-forward svc/api 8001:8000 >/dev/null & sleep 4
start=$(date +%s)
$PY scripts/service_test.py --url http://127.0.0.1:8001 --jobs 12 --backend mock >"$out/kubernetes.json" & test=$!
most=0
while kill -0 $test 2>/dev/null; do n=$(replicas); [ "$n" -gt "$most" ] && most=$n; sleep 2; done
wait $test
say "kubernetes: $(cat "$out/kubernetes.json")"
say "kubernetes: most workers at once: $most"
for _ in $(seq 60); do [ "$(replicas)" = 0 ] && break; sleep 3; done
say "kubernetes: workers $(( $(date +%s) - start )) s after the jobs were sent: $(replicas)"
[ "$most" = 3 ] && [ "$(replicas)" = 0 ] && say "RESULT: passed" || { say "RESULT: failed"; exit 1; }
