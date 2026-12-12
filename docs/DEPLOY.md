# Deployment

| Part | State |
|---|---|
| API + Redis + three workers in Docker Compose | Run in CI on every push, with mock models; one worker is killed in the middle of a job |
| Kubernetes with autoscaling | Run in CI on a throw-away cluster with mock models: 0 -> 3 -> 0 workers |
| Both, on Google Cloud | Run on Google Cloud Shell (4 vCPU, 15 GB) on 2026-12-12 with mock models: Compose 9 of 9 jobs with a worker killed; Kubernetes + KEDA 12 of 12 jobs, 0 -> 3 -> 0 workers. A temporary machine, not a deployment. [Log](../results/cloudshell/log.txt), `scripts/cloudshell_test.sh` |
| Google Cloud (Terraform, GKE with L4 GPUs) | Validated and rendered in CI. **Never applied**: it costs money |
| One real GPU (T4) | 3 jobs; one worker killed in the middle of a job; nothing lost. See [REPORT.md](REPORT.md#queue-with-real-models) |
| A rented GPU machine, open to the internet | One-hour trial on RunPod (2 x RTX A4000) on 2026-12-12: `scripts/serve_gpu.sh`, 4 jobs sent from a laptop through the public address, 0 lost; Cloudflare tunnel in front, exported pictures cached at the edge (`HIT`). Stopped after the trial. [Results](../results/runpod/README.md) |
| Several GPUs at once | Run on RunPod (2 x RTX PRO 4000) on 2026-12-12: Redis queue 2.00x faster on 2 GPUs, a killed worker lost nothing; Ray Serve 1.93x, a killed replica lost 1 of 8 requests without a retry. Also vLLM, Triton, KServe. Stopped afterwards. [Results](../results/serving/README.md) |
| KServe | Predictor and InferenceService run in CI on kind (mock model); the GPU InferenceService is checked against the CRD, **not deployed** |
| BytePlus, no GPU | Live on 2026-12-12 ([results](../results/byteplus/README.md)): queue + 2 workers with Seedream 4.5 and Seed, 4 of 4 jobs to approval, one exported with watermark and C2PA (Redis was in-process fakeredis). Seedance video **not run** |

## How it works

```mermaid
flowchart LR
  U[Client or n8n] -- API key --> A[API<br/>no GPU]
  A -- job --> R[(Redis stream)]
  R --> W1[Worker<br/>GPU 1]
  R --> W2[Worker<br/>GPU 2]
  A <--> D[(Shared disk<br/>runs and audit logs)]
  W1 --> D
  W2 --> D
```

- **A job is delivered at least once.** A worker holds a lease and renews it. If it dies, the lease runs out and
  another worker takes the job.
- **Running it twice is safe.** The state of a run is rebuilt from its audit log, so the second worker goes on from
  the last finished step. A worker that lost its lease is refused before it can write.
- **A job that keeps failing** goes to a dead list after three deliveries. `GET /queue` shows how many there are.
- **One worker per GPU**, with at least 16 GB of main memory. A worker that is told to stop finishes its picture first.

## On one machine

```bash
cp .env.example .env      # fill in your own secrets
docker compose up --build --scale worker=3                       # no GPU, mock models
docker compose -f compose.yaml -f compose.gpu.yaml up --build    # two GPUs (not run yet)
```

```bash
curl -X POST localhost:8000/jobs -H "X-API-Key: ..." -H "Content-Type: application/json" -d '{"brief": "Sonbahar için fincan"}'
```

| Address | What |
|---|---|
| `/healthz`, `/readyz` | Is it up; can it reach Redis. No key needed |
| `/queue`, `/metrics` | Waiting, running and dead jobs; `/metrics` is in Prometheus format |
| `/docs` | All endpoints |

**n8n:** when keys are on, give the HTTP nodes a Header Auth credential: `X-API-Key` with a `service` key.

Logs are one JSON object per line with run id, worker and request id. Brief texts are not logged.

## On Google Cloud

1. `cd deploy/terraform && terraform init && terraform apply -var project=... -var admin_cidr=<your IP>/32`
2. Build the two images in [docker/Dockerfile](../docker/Dockerfile) and push them to the registry it prints.
3. Install [KEDA](https://keda.sh), create the secret `aigc` (`REDIS_PASSWORD`, `AIGC_API_KEYS`).
4. Put your project and region in [deploy/k8s/gke](../deploy/k8s/gke/kustomization.yaml), then `kubectl apply -k deploy/k8s/gke`.

| Topic | Design |
|---|---|
| **IAM** | Cluster nodes can write logs and pull images, nothing else. Pods get no Kubernetes token |
| **Network** | Private nodes. The Kubernetes API answers one address range. The service has no public address |
| **Scaling** | KEDA counts outstanding jobs: one worker each, up to 3, and 0 when idle. A quota of 3 GPUs is a hard stop on cost |
| **Cost** | Runs even when idle: two shared disks of 1 TiB (the smallest Filestore offers), the cluster fee, NAT. See the price page before applying |
| **Single points of failure** | One Redis, one API copy |

## Not done yet

A standing deployment (the RunPod trial was stopped), personal login (SSO), Redis with a replica, object storage instead of a shared disk,
load tests on real GPUs.

## Build or buy?

BytePlus ModelArk list prices, read from its
[pricing page](https://docs.byteplus.com/docs/en/modelark/model-pricing.md) on 2026-12-11. The page shows no
update date; check again before quoting.

| Model | Price |
|---|---|
| Seedream 5.0 flash | 0.018 USD / image |
| Seedream 5.0 lite | 0.035 USD / image |
| Seedream 5.0 pro, up to 1.5K | 0.045 USD / image |
| Seedance 2.0 mini, 5 s at 720p | about 0.38 USD / video (the page's example) |
| Seedance 1.0 pro fast, 5 s at 720p | about 0.10 USD / video (the page's example) |

Images blocked by moderation are not billed.

**Break-even.** A GPU rented by the hour at price `P` USD is cheaper than an API at `A` USD per image only above

```
images per hour  >  P / A
```

Example of the method: for every 1 USD of hourly GPU price, an API at 0.018 USD is matched at about 56 images
per hour. Two things decide it: whether the GPU can make that many (that number is in
[BENCHMARK.md](BENCHMARK.md)), and whether there is that much work *every* hour it is switched on. Engineer time
is extra on the build side.

| | Build (this repo) | Buy (hosted API) |
|---|---|---|
| Best when | Steady volume, custom LoRA, data must stay inside | Uneven volume, fast start, best quality without training |
| Brand consistency | Own LoRA | Reference images |
| Who keeps it running | You | The provider |
| Lock-in | Low | Higher |

**What I would tell a customer:** start with the API to prove the campaign works. Move the steady, high-volume
part to your own GPU only once the measured volume passes break-even. The checking, approval and audit steps
in this repo do not change either way: only the generator is swapped.
