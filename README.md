# Brand-consistent AIGC pipeline

[![test](https://github.com/Alicanefee/brand-consistent-aigc-pipeline/actions/workflows/test.yml/badge.svg)](https://github.com/Alicanefee/brand-consistent-aigc-pipeline/actions/workflows/test.yml)

**Early-stage production pilot** with a coffee brand, whose name is confidential. This repository uses a
fictional stand-in, Kumrel Kahve, so no brand data is published here: every result below was measured on the
stand-in. See [Status](#status).

A Turkish marketing brief goes in. On-brand product images come out, checked by a vision model, approved by a
person, watermarked and signed. Every step is logged.

**Türkçe özet:** Türkçe brief'ten marka kurallarına uygun ürün görseli ve kısa video üreten, çıktıyı görsel dil
modeliyle (VLM) denetleyen, başarısızsa yeniden deneyen ve insan onayı olmadan hiçbir şeyi dışa aktarmayan bir
üretim hattı.

```mermaid
flowchart LR
  B[Turkish brief] --> K{Blocklist}
  K -- blocked --> X[Stop]
  K --> P[Spec and prompt]
  P --> G[ComfyUI or diffusers<br/>SDXL + brand LoRA]
  G --> Q{Checks<br/>Qwen2.5-VL, CLIP,<br/>NSFW, colour}
  Q -- fail, under 3 tries --> P
  Q -- fail, 3 tries used --> M[Manual review]
  M -- one more try --> P
  Q -- pass --> H{Person approves?}
  H -- changes --> P
  H -- yes --> E[Watermark + C2PA<br/>export]
```

## Status

| Module | Code | Tested without a GPU | Run on a GPU |
|---|---|---|---|
| A. Image generation (diffusers, ComfyUI) | done | yes: tiny models; ComfyUI API mocked | yes: SDXL, LCM, ComfyUI; FLUX in 4-bit |
| B. Brand LoRA | done | data preparation | yes: on 3D renders, and on 17 real product photos of the pilot brand ([numbers](results/lora_pilot/summary.json)); colours not learned yet |
| C. Image to video | done | no | yes |
| D. VLM check | done | yes: scripted answers, tiny model | yes; agreement with a person **not yet** |
| E. Agent loop, approval, audit log | done | yes | yes, up to human approval |
| E. n8n workflow | done | imported into n8n 1.123 and run with mock models: approve, request changes, reject ([results](results/n8n/README.md)) | **not yet** with real models |
| F. Benchmark | done | yes: tiny model | yes: T4, L4 and RTX A4000. A100 **not yet** |
| G. Watermark, C2PA | done | yes | not needed |
| H. Queue, workers, API keys, JSON logs | done | yes: real Redis in CI | yes: one T4, 3 jobs, one worker killed; RunPod A4000, 4 jobs sent from outside |
| I. Docker Compose, Kubernetes autoscaling | done | yes: in CI and on Google Cloud Shell, mock models | **not yet** |
| J. Google Cloud (Terraform) | done | validated only, never applied | **not yet** |
| K. Run on a rented GPU, CDN in front | done | public-asset route tested | yes: one-hour RunPod trial behind Cloudflare, see [results/runpod](results/runpod/README.md); stopped afterwards |
| L. Other serving: Ray Serve, vLLM, Triton, KServe, TensorRT | done | KServe on kind in CI, Ray Serve with mock replicas | yes: 2 x RTX PRO 4000 on RunPod, see [results/serving](results/serving/README.md); KServe on a GPU cluster **not yet** |
| BytePlus ModelArk (Seedream, Seedance, Seed) | done | yes: fake server | **live** ([results](results/byteplus/README.md)): Seedream 4.5 pictures 12/12 through the gate, reference photo kept the product in 7/8 (0/8 without), whole service with 2 workers 4/4; Seed checker. Seedance video **not run** (needs a 30 USD plan) |

## Measured

| Seconds per image, 1024 px | Tesla T4 | NVIDIA L4 |
|---|---|---|
| SDXL, 30 steps | 28.6 | 11.2 |
| SDXL + LCM, 4 steps | 6.5 | 2.8 |
| SDXL, 4 images at once | out of memory | 12.5 |
| FLUX.1-schnell, 4 steps | not run | out of memory |
| FLUX.1-schnell in 4-bit, 4 steps | not run | 7.8 |

- **Fast settings:** 4-step LCM scored about the same as 30-step SDXL on prompt match (12 images each). The test is
  too coarse to show small losses.
- **Queue:** 3 jobs with real models on a T4; a worker killed in the middle of a job lost nothing.
- **Brand LoRA:** closer to the product in 12 of 12 pairs (the product images are 3D renders).
- **Known weakness:** the automatic check did not notice a cup that is not the brand's. A comparison with reference
  photos is now built in, but its threshold is provisional and it is off until photos are added.

Details: [docs/BENCHMARK.md](docs/BENCHMARK.md) and [docs/REPORT.md](docs/REPORT.md).

## Run it on ByteDance models

The generator and the checker can be swapped for BytePlus ModelArk: Seedream for images, Seedance for video, Seed
for checking. Approval, audit log and content credentials stay the same. See [docs/BYTEPLUS.md](docs/BYTEPLUS.md).

## Try it without a GPU

Needs Python 3.11 or newer.

```bash
pip install -e ".[api,governance,dev]"
pytest
python scripts/run_brief.py "Sonbahar için sıcak bir kahvaltı masasında fincan" --by "Your Name" --mock
```

The mock run draws a placeholder and uses scripted checks. It shows the control flow, not image quality.

## Run it for real

In Google Colab with a GPU, in this order: `01_generate`, `02_lora_train`, `04_vlm_qa`, `05_benchmark`,
`03_img2vid`, all in [notebooks/](notebooks/).

**n8n:** start the API with `uvicorn aigc.api:app`, import [n8n/aigc_pipeline.json](n8n/aigc_pipeline.json), then
POST `{"brief": "...", "requested_by": "..."}` to the webhook. Steps and a run log: [results/n8n](results/n8n/README.md). n8n calls the pipeline API, and the pipeline
calls ComfyUI, so the rules hold whichever one drives.

## Where things are

| Path | What |
|---|---|
| [src/aigc/](src/aigc/) | The pipeline. Start at `orchestrator.py` |
| [configs/](configs/) | Brand rules, state machine, prices |
| [workflows/](workflows/), [n8n/](n8n/) | ComfyUI and n8n files |
| [docs/REPORT.md](docs/REPORT.md) | Need, success criteria, results |
| [docs/BENCHMARK.md](docs/BENCHMARK.md) | Speed, memory, cost |
| [docs/GOVERNANCE.md](docs/GOVERNANCE.md) | Licences, watermark, C2PA, audit log |
| [docs/BYTEPLUS.md](docs/BYTEPLUS.md) | ByteDance model integration |
| [deploy/](deploy/), [compose.yaml](compose.yaml) | Docker, Kubernetes, Terraform |
| [docs/DEPLOY.md](docs/DEPLOY.md) | Queue, deployment, build or buy |

## Measurement policy

- Every number comes from a run, with GPU, date and seed. A test fails if `BENCHMARK.md` differs from the raw CSV.
- No cost is shown without a dated price source.
- Out-of-memory failures are reported, not hidden.
- Nothing untested is described as tested.

Code: MIT. Model weights have their own licences: see [docs/GOVERNANCE.md](docs/GOVERNANCE.md).
