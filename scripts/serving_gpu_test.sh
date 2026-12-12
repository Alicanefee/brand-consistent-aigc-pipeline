#!/usr/bin/env bash
# All serving measurements on one machine with 2 GPUs of 24 GB (e.g. a RunPod pod). Results: results/serving/
#   1. Redis queue: 1 vs 2 GPUs, a worker killed   (scripts/multi_gpu_test.sh)
#   2. Ray Serve: 1 vs 2 replicas, a replica killed, with and without retry
#   3. checker: transformers 4-bit, transformers bf16, vLLM (separate venv, GPU 1)
#   4. Triton (PyTriton) with dynamic batching, SDXL + LCM 4 steps
#   5. KServe predictor on the GPU (no Kubernetes)
#   6. TensorRT UNet (separate venv with torch-tensorrt)
set -uo pipefail
cd "$(dirname "$0")/.."
out=results/serving; mkdir -p "$out"; log="$out/log.txt"
say() { echo "$(date -u +%T) $*" | tee -a "$log"; }
export HF_HOME=${HF_HOME:-/workspace/hf} PYTHONPATH=src
pip install -q --ignore-installed cryptography PyJWT blinker && pip install -q -e ".[api,queue,governance,gpu,ray,triton,kserve]" || { say "install failed"; exit 1; }
(python -m venv /workspace/vllm-env && /workspace/vllm-env/bin/pip install -q vllm >"$out/vllm_install.txt" 2>&1) &
vllm_install=$!

say "1 redis queue"; bash scripts/multi_gpu_test.sh >"$out/redis_queue.txt" 2>&1; tail -3 results/multigpu/log.txt | tee -a "$log"
say "2 ray"; python scripts/ray_bench.py --jobs-per-gpu 4 --out "$out/ray.json" 2>&1 | grep '^{' | tee -a "$log"; ray stop >/dev/null 2>&1

say "3 checker"
python - <<'P'
import sys; sys.path.insert(0, "src")
from aigc.generators import DiffusersGenerator
from aigc.schemas import GenParams
from pathlib import Path
d = Path("outputs/vlm_set"); d.mkdir(parents=True, exist_ok=True)
g = DiffusersGenerator("sdxl-lcm")
scenes = ["on a wooden table", "in a cafe window", "on a marble counter", "held in a hand outdoors"]
for i in range(16):
    p = GenParams(prompt=f"photo of a ceramic coffee cup {scenes[i % 4]}, natural light", steps=4, cfg=1.5, seed=i)
    g.generate(p).save(d / f"{i:02d}.png")
P
for w in transformers transformers-bf16; do CUDA_VISIBLE_DEVICES=0 python scripts/vlm_bench.py --images outputs/vlm_set --way $w --out "$out/vlm_$w.json" | tee -a "$log"; done
wait $vllm_install
CUDA_VISIBLE_DEVICES=1 /workspace/vllm-env/bin/vllm serve Qwen/Qwen2.5-VL-7B-Instruct --port 8021 --max-model-len 8192 \
  --limit-mm-per-prompt '{"image": 1}' >"$out/vllm_server.txt" 2>&1 & vllm=$!
for _ in $(seq 900); do curl -fs localhost:8021/health >/dev/null && break; sleep 2; done
curl -fs localhost:8021/health || say "vLLM did not start"
python scripts/vlm_bench.py --images outputs/vlm_set --way vllm --concurrency 1 4 8 --out "$out/vlm_vllm.json" | tee -a "$log"
kill $vllm; sleep 10

say "4 triton"
CUDA_VISIBLE_DEVICES=0 python scripts/triton_serve.py serve --kind sdxl-lcm --steps 4 >"$out/triton_server.txt" 2>&1 & tr=$!
for _ in $(seq 600); do grep -q "triton ready" "$out/triton_server.txt" && break; sleep 2; done
python scripts/triton_serve.py bench --concurrency 1 2 --requests 8 --out "$out/triton.json" | tee -a "$log"
kill $tr; sleep 10

say "5 kserve on the GPU"
CUDA_VISIBLE_DEVICES=0 AIGC_BACKEND=diffusers AIGC_KIND=sdxl-lcm python -m aigc.kserve_model --grpc_port 8091 >"$out/kserve_server.txt" 2>&1 & ks=$!
for _ in $(seq 600); do curl -fs localhost:8080/v1/models/aigc-sdxl | grep -q true && break; sleep 2; done
for i in 0 1 2 3 4 5; do curl -s -o /dev/null -w "kserve request $i: %{time_total} s\n" -X POST localhost:8080/v1/models/aigc-sdxl:predict \
  -H 'Content-Type: application/json' -d "{\"instances\": [{\"prompt\": \"photo of a ceramic coffee cup\", \"seed\": $i, \"steps\": 4, \"cfg\": 1.5}]}"; done | tee -a "$log"
kill $ks; sleep 5

say "6 tensorrt"
python -m venv --system-site-packages /workspace/trt-env && /workspace/trt-env/bin/pip install -q torch-tensorrt >"$out/trt_install.txt" 2>&1
CUDA_VISIBLE_DEVICES=0 /workspace/trt-env/bin/python scripts/benchmark.py --group trt --runs 3 --csv "$out/tensorrt.csv" 2>&1 | tail -6 | tee -a "$log"
say "SERVING_DONE"
