# RunPod trial, 2026-12-12

A trial of the service on a rented GPU machine, opened at about 06:05 UTC and stopped at about 06:54 UTC.
Nothing here was measured on the pilot brand: the brief and brand rules are the Kumrel Kahve stand-in.

| | |
|---|---|
| Machine | RunPod pod, 2 x NVIDIA RTX A4000 (16 GB each), image `runpod/pytorch:3.1.0-cu1320-torch280-ubuntu2404` |
| Price | 0.51 USD/hour for the pod, read from the RunPod console |
| Started with | `scripts/serve_gpu.sh start`: Redis, the API on port 8000 with role keys, one worker on GPU 0 |
| Public addresses | RunPod's HTTPS proxy, a Cloudflare quick tunnel, and a named Cloudflare tunnel on the user's own domain |

## Jobs sent from outside

`scripts/service_test.py --jobs 4 --backend diffusers:sdxl --export` against the public RunPod address:

```json
{"jobs": 4, "seconds": 339.3, "pictures": 4, "lost": 0, "repeated_steps": 0, "queue": {"outstanding": 0, "running": 0, "dead": 0}}
```

The 339 s includes the worker's first model download and load. Checked from a laptop, through the public address:

- `GET /healthz` 200, `GET /readyz` 200.
- `GET /queue` and `POST /jobs` without a key: 401.

## CDN: Cloudflare in front of the API

`GET /assets/{run_id}.png` serves only exported pictures (approved, watermarked, C2PA-signed), without a key,
with `Cache-Control: public, max-age=31536000, immutable`. Anything else is a 404.

Measured from a laptop with `curl`, on one 1.5 MB exported picture:

| Address | Result |
|---|---|
| Quick tunnel (`*.trycloudflare.com`), Dubai edge | 6 of 6 `cf-cache-status: DYNAMIC`: quick tunnels do not cache |
| Named tunnel on the user's own domain, London edge | 1st `MISS`, then 5 of 5 `HIT` (`Age` 2 to 12 s) |
| Through the edge, `/healthz`, `/queue` | `DYNAMIC` and 401: API answers are not cached and keys still apply |
| Not-exported picture through the edge | 404 |

Edge and origin returned the same bytes. **The cache did not make it faster from this laptop:** first byte took
0.38–0.56 s from the London edge and 0.06–0.44 s straight from the RunPod proxy, and the whole download took about
1.1 s either way. Faster first bytes would need an edge near both the user and the cache; this was not measured.

## Speed and quality on the A4000

GPU 1 ran the benchmarks while GPU 0 served jobs.

- Speed: `scripts/benchmark.py --group sdxl` and `--group lcm`, 3 runs per case, in `results/benchmark.csv`
  and [docs/BENCHMARK.md](../../docs/BENCHMARK.md#nvidia-rtx-a4000).
- Quality: `scripts/quality_eval.py --skip-flux`, 12 pictures per setting, in [quality_a4000.json](quality_a4000.json).

| Setting | s/image (benchmark) | CLIP prompt match | Similarity to 30 steps | Passed check | Palette coverage |
|---|---|---|---|---|---|
| SDXL, 30 steps | 11.33 | 0.2870 | 1.0 | 12 of 12 | 0.884 |
| SDXL, 8 steps | 3.63 | 0.2979 | 0.920 | 12 of 12 | 0.870 |
| SDXL + LCM, 8 steps | 5.03 | 0.2951 | 0.909 | 12 of 12 | 0.849 |
| SDXL + LCM, 4 steps | 2.91 | 0.2953 | 0.921 | 12 of 12 | 0.864 |

- SDPA against plain attention: 11.33 s against 23.29 s, 2.06x.
- torch.compile: 10.59 s, 1.07x, after a 152 s first call. Worth it only for a worker that stays up.
- Batch 4 at 1024 px does not fit in 16 GB, with or without LCM.

## Not done

- **Two-GPU scaling was not measured.** `scripts/multi_gpu_test.sh` stopped at the start because pip could not
  replace the system `cryptography` package; after the fix the two GPUs were split between serving and benchmarks.
- **FLUX on the A4000 was not run.** Hugging Face refused the download without a token (`GatedRepoError: 401`), and no
  token was put on the rented machine.
- The per-picture quality rows and the pictures were not copied off the pod before it was stopped; only the summary
  above was kept.

## Stopped

The pod was stopped at about 06:54 UTC. The RunPod balance went from 15.19 to 14.83 USD: **0.36 USD** for the trial,
including the earlier install. The Cloudflare tunnel and its DNS name still exist but point at nothing.
