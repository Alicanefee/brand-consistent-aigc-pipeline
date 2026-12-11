# Deployment notes

> **Status: desk research.** The Dockerfile has not been built, nothing here has run in a cloud, and no
> BytePlus API call has been made. This page is replaced by results as they come in.

## Running ComfyUI as an API

```bash
docker build -t comfy-api .
docker run --gpus all -p 127.0.0.1:8188:8188 -v /models:/app/models comfy-api
```

Model files stay outside the image: they are many gigabytes and change on their own schedule.

| Topic | Design |
|---|---|
| **Security** | ComfyUI and the pipeline API have no login. Keep both on a private network behind a gateway. |
| **Queue** | ComfyUI runs one job at a time per process. For more, put a queue (Redis, SQS) in front of several workers. |
| **Scaling** | One worker per GPU. Scale on queue length; GPU use is near 100% whenever a job runs, so it tells you little. |
| **Cold start** | Image pull + loading the model. Keep one worker warm, or store models on a fast local disk. |
| **Failure** | The client times out and the run ends as FAILED in the audit log. |
| **Storage** | Run folders are on local disk. Several workers need object storage. |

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
