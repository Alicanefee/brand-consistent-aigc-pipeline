# Evaluation report: Kumrel Kahve (sample brand)

> The pipeline is in an early-stage production pilot with a coffee brand whose name is confidential. Kumrel Kahve
> is a fictional stand-in for it: the results here were measured on the stand-in, not on the brand's data.
> Cells marked *not measured* are empty on purpose.

## 1. Need

A small e-commerce coffee brand (the pilot brand) makes campaign images by hand. It wants to send a short Turkish brief and get
back on-brand product images and a short video, with nothing published unless a person approves it.

## 2. Success criteria (set before measuring)

| # | Question | Target | Result |
|---|---|---|---|
| 1 | Does the LoRA make images look more like the product? | Better in at least 9 of 12 pairs | **Met: 12 of 12**, on 3D renders (see 4) |
| 2 | Do briefs reach approval without rework? | At least 70% within 3 attempts | 3 of 3 passed the automatic check (1, 1 and 2 attempts); **too few to conclude**, and no person has approved them yet |
| 3 | Does the gate stop bad images? | Lets through at most 10% of images a person rejects | *not measured*: needs a person's labels. Warning sign in section 4 |
| 4 | How fast is one image on a T4? | Under 60 s | **Met: 28.6 s** (median of 3) |
| 5 | Can anything be exported without approval? | Never | **Met**: the only path to export passes approval (automated test) |

## 3. Solution

Turkish brief -> structured spec -> prompt -> ComfyUI -> checks -> retry (3 at most) -> person -> watermark +
C2PA -> export. Every step is in a hash-chained log.

Design choices:

- **The state machine picks the next step, not the LLM.** Behaviour is predictable and auditable.
- **The VLM answers yes/no questions; code computes the score.** Models are unreliable at "rate this 0-100".
- **Colour is measured in code**, not asked of the VLM.
- **The check fails closed.** If the VLM returns nonsense, the image is rejected.
- **VLM free text never enters the next prompt**, so writing inside an image cannot steer the system.

## 4. Results

All measured on 2026-12-11 on Colab: speed on a Tesla T4 and an L4, everything else on the T4.

| Area | Where | Status |
|---|---|---|
| LoRA off/on | `results/lora/` | measured |
| Speed and VRAM | [BENCHMARK.md](BENCHMARK.md) | measured on T4 and L4; A100 not run |
| Brief to approval | below | run on 3 briefs, stopped at human approval |
| Gate against a person | `scripts/qa_agreement.py` | not measured |
| Watermark survival | [GOVERNANCE.md](GOVERNANCE.md#6-invisible-watermark) | measured |

### LoRA

| 12 pairs, same prompt and seed | Without | With |
|---|---|---|
| CLIP similarity to 5 unseen product images | 0.652 | **0.826** |
| Pixels in brand colours | 83% | **98%** |
| CLIP match with the prompt | 0.284 | 0.279 |
| Accepted by the automatic check | 12 | 12 |

Trained on 25 images: rank 16, alpha 16, learning rate 1e-4, 800 steps, batch 1, 1024 px, min-SNR gamma 5,
8-bit Adam. About 48 minutes on a T4.

Read this with care:

- **The product images are 3D renders** of the sample brand's cup (`scripts/render_product.py`), not photos.
- **Part of the gain may be background.** The renders have plain backdrops, and the LoRA sometimes copies them in
  place of the requested scene. CLIP similarity cannot separate the cup from its background.
- **The design is not always right.** In the ComfyUI run the cup came out with a cream rim and no green band.

### LoRA on real product photos (pilot brand)

Trained on 17 real product photos of the pilot brand, used with the owner's written permission; 3 more held out for
scoring. The photos, the brand rules, the LoRA and its pictures stay outside this repository
([numbers](../results/lora_pilot/summary.json)). Same settings as above, 800 steps in 25 minutes on an RTX A4000.

| 12 pairs, same prompt and seed | Without | With |
|---|---|---|
| CLIP similarity to the 3 held-out photos | 0.610 | **0.689** (better in 11 of 12) |
| CLIP match with the prompt | **0.315** | 0.283 (better in 1 of 12) |
| Pixels in brand colours | 0.618 | 0.601 |
| Passed the check (incl. similarity to the product ≥ 0.74) | 0 | 2 |

Read this with care:

- **It learned the shape and the logo layout, not the colours.** Bags came out flat-bottomed with the logo where the
  real one sits, but in kraft and gold rather than the brand's navy, black and light blue, and the logo text garbled.
- The gain is smaller than with the 3D renders (0.65 → 0.83): real photos vary more, and 17 is few.
- Prompt match drops, so the LoRA pulls pictures toward the product photos at some cost to the scene.
- Only 3 held-out photos: the similarity number is rough.
- Next: more photos per colour, the colour named in each caption, and a person judging the pairs.

### The check is too lenient about brand

It accepted all 12 images made *without* the LoRA, where the cup is not the brand's cup. It asks whether there is
a good-looking cup, not whether it is *this* cup. **The automatic check does not guarantee brand consistency**;
the person approving does.

Since then the check can compare a picture with reference photos (`data/reference/`). The threshold of 0.74 is
provisional: it lies between the two groups above (0.57 to 0.70 without the LoRA, 0.78 to 0.88 with it), so it was chosen on the data it
would be judged by. It has not been tested on new pictures.

### Speed against quality

Same 4 scenes and 3 seeds for each setting, on a T4. Raw scores: `results/quality/scores.csv`.

| Setting | s/image | CLIP prompt match | Pixels in brand colours | Similarity to 30 steps | Accepted |
|---|---|---|---|---|---|
| SDXL, 30 steps | 26.6 | 0.290 | 88% | 1.00 | 12 of 12 |
| SDXL, 8 steps | 8.0 | 0.297 | 86% | 0.93 | 12 of 12 |
| SDXL + LCM, 8 steps | 10.1 | 0.293 | 84% | 0.90 | 12 of 12 |
| SDXL + LCM, 4 steps | 5.7 | 0.288 | 84% | 0.89 | 12 of 12 |

**LCM at 4 steps is 4.7 times faster with no clear loss in these scores.** The scores are coarse: every picture was
accepted. Looking at the pictures shows more: in one rainy-window scene, LCM left out the rain. No person has
rated them. FLUX was not part of this run.

### Queue with real models

One T4, Redis, the API, and a worker killed (`kill -9`) in the middle of the first of 3 jobs
(`scripts/gpu_service_test.sh`). A second worker finished all 3 in 299 s, including its own start-up. Nothing was lost and
no step ran twice. A job takes about 55 s once the models are loaded.

In the first attempt the second worker ran out of **main** memory (10.7 GiB in use on a 12.7 GB machine), because SDXL moves
between the GPU and main memory. Returning freed memory to the system brought the peak to 9.3 GiB (one run). Plan for
at least 16 GB of main memory per worker.

### On a rented GPU, behind a CDN

A one-hour trial on RunPod (2 x RTX A4000, 16 GB), stopped afterwards ([results](../results/runpod/README.md)).
GPU 0 served jobs sent from a laptop through the public address: 4 of 4 exported, 0 lost, 339 s including the first model
load. GPU 1 ran the speed and quality scripts at the same time. On the A4000 the fast settings keep their quality as on the
T4: LCM 4 steps is 3.9x faster than 30 steps (2.91 s against 11.33 s), all 12 pictures pass the check, similarity to the
30-step picture 0.921. Batch 4 at 1024 px does not fit in 16 GB.

Exported pictures have a public, cacheable address. Behind a Cloudflare tunnel on a real domain the edge cached them
(`MISS`, then `HIT`), while API answers stayed uncached and keyed. From the test laptop this was **not** faster than going
to the origin directly.

### Two GPUs, and other ways to serve

On 2 x RTX PRO 4000 (24 GB), stopped afterwards ([results](../results/serving/README.md)):

- **Scaling.** The Redis queue went from 3.21 to 6.43 jobs a minute with a second GPU (2.00x); Ray Serve from 8.16 to
  15.71 (1.93x). A worker killed in the middle of a job lost nothing in the queue; a Ray replica killed the same way
  lost 1 of 8 requests unless the client retried.
- **Checker on vLLM.** Qwen2.5-VL-7B served by vLLM checked 187 images a minute with 8 requests at once, against 16
  in-process (4-bit) and 21 (bf16). One request at a time it was no faster. Yes/no answers matched bf16 in 78 of 80.
- **Triton** with dynamic batching: 1.76 s per image against 1.93 s one at a time, at twice the latency.
  **KServe** predictor: 2.05 s per request against 1.79 s for a direct call.
- **TensorRT** (Torch-TensorRT through `torch.compile`) made SDXL about 2x *slower* (15.9 s against 7.5 s; LCM 2.4 s
  against 1.7 s): many graph breaks. A full UNet engine export was not tried.

### Other runs

| Run | Result |
|---|---|
| Same seed twice (diffusers) | identical image |
| 4 images at once | out of memory; fits with VAE slicing (12.8 GB), at 31.4 s/image (one run), so no faster |
| FLUX.1-schnell on an L4 | out of memory at full size; 7.8 s/image in 4-bit, 16.5 GB (`scripts/flux_4bit.py`). Quality against SDXL not compared |
| ComfyUI, base and LoRA workflows | both work: 68.7 s and 50.0 s, including model loading |
| Video, SVD XT, 25 frames | 455 s for 3.6 s of video, 13.3 GB |

## 5. Platform requirements and feedback

Found while building.

| Finding | Requirement |
|---|---|
| Two models in a common stack had licences that block commercial use | Show the licence at the moment a model is chosen |
| The common fast watermark did not survive JPEG | State watermark robustness in the docs |
| Diffusion models cut prompts at 77 tokens without warning | Warn when a prompt is cut |
| The thresholds need labelled images to calibrate | Offer a labelling view next to the results |

## 6. Limits

One product, one brand, one person's labels. The scores are similarity measures, not proof that customers
prefer the images. Speed was measured on two GPUs; everything else ran once, on one. The queue has run with 3 real jobs on one GPU; not under real load.

## 7. Next steps

A person's labels for row 3, real product photos, and the reference check tested on new pictures. Then: several
real GPUs, a deployment on Google Cloud, personal login, object storage.
