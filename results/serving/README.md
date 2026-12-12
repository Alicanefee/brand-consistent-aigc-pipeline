# Serving on two GPUs: Redis queue, Ray Serve, vLLM, Triton, KServe, TensorRT

One RunPod pod, 2 x NVIDIA RTX PRO 4000 Blackwell (24 GB each), torch 2.8.0, 2026-12-12. Script:
[scripts/serving_gpu_test.sh](../../scripts/serving_gpu_test.sh). Numbers: [summary.json](summary.json).
Short runs on one machine: they show how each option behaves, not production capacity.

## Two GPUs instead of one

| | 1 GPU | 2 GPUs | Speed-up | Worker / replica killed mid-job |
|---|---|---|---|---|
| Redis queue (our API + workers; job = generate + check) | 3.21 jobs/min | 6.43 jobs/min | **2.00x** | 0 of 4 lost; the restarted worker took the job over |
| Ray Serve 2.61 (generation only) | 8.16 jobs/min | 15.71 jobs/min | **1.93x** | 1 of 8 lost without retry; 0 of 8 with one client retry |

The two rows do different work per job (the queue job also runs the checker and uses CPU offload), so compare the
speed-ups, not the rates. The difference that matters: the Redis queue hands an unfinished job to another worker by
itself; Ray Serve fails the request that was on the dead replica, so the caller has to retry.

## The checking model (Qwen2.5-VL-7B), 16 generated images

| | Images/min | s per image | GPU memory | Same yes/no answers as bf16 |
|---|---|---|---|---|
| transformers, 4-bit (how the pipeline runs it) | 16.1 | 3.71 | 6.8 GB | 78 of 80 |
| transformers, bf16 | 21.4 | 2.79 | 17.0 GB | (reference) |
| vLLM, bf16, 1 request at a time | 23.7 | 2.54 | own GPU | 78 of 80 |
| vLLM, 4 at a time | 97.3 | 2.43 | | |
| vLLM, 8 at a time | **187.3** | 2.47 | | |

All 16 answers were valid JSON every time. vLLM's gain comes from batching requests from many callers; one request at
a time it is about as fast as transformers. So it pays off when several workers share one checker
(`VLLM_URL=...`), which the pipeline now supports. 16 images is a short run.

## Behind a server, SDXL + LCM 4 steps, 1024 px

| | s per image | Median latency |
|---|---|---|
| Direct call (benchmark, same GPU) | 1.79 | |
| Triton (PyTriton), 1 request at a time | 1.93 | 1.93 s |
| Triton, 2 at a time, dynamic batching | **1.76** | 3.51 s |
| KServe predictor (V1 protocol, PNG in base64) | 2.05 (median of 6) | |

Triton's batching gave about 9% more throughput at twice the latency per request. KServe also ran on kind in CI
(mock model), see the `serving` job; the GPU InferenceService is checked against the CRD but not deployed.

## TensorRT (Torch-TensorRT 2.8, UNet compiled)

One RTX PRO 4000, float16 on both sides, 1024 px, median of 3 runs
([CSV](tensorrt.csv)). The UNet goes through `torch.compile(backend="torch_tensorrt")`; for LCM the LoRA is
first baked into the UNet weights, because a compiled UNet cannot switch adapters.

| | PyTorch | TensorRT UNet | First call with TensorRT | GPU memory |
|---|---|---|---|---|
| SDXL, 30 steps | **7.49 s** | 15.88 s | 81 s (engine build) | 12.1 -> 16.3 GB |
| SDXL + LCM, 4 steps | **1.68 s** | 2.44 s | 67 s | 12.3 -> 16.3 GB |

**TensorRT made it slower here, about 2x.** The compile log shows many graph breaks, so large parts of the UNet still
run in PyTorch with hand-offs between the two. A full engine export of the UNet (fixed shapes, ONNX -> TensorRT)
was not tried; that is the next step before judging TensorRT itself. A first attempt failed in two ways, both fixed:
a newer Torch-TensorRT pulled in torch 2.15 and broke diffusers, and the LCM adapter could not be switched on the
compiled UNet.

## Problems met on the way

- RunPod's own proxy holds ports 8001 and 8081: vLLM and KServe's gRPC port had to move (8021, 8091).
- Hugging Face rate-limited anonymous downloads (HTTP 429) once; that run was repeated.
- A first Ray kill run fired after the jobs had finished; it was repeated with the kill while jobs were queued.

Cost: 0.87 USD for the two-GPU session (2 x 0.57 USD/h) and 0.10 USD for the TensorRT re-run on one GPU.
