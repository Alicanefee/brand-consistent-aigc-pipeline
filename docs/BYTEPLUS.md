# BytePlus ModelArk integration

The same pipeline can run on ByteDance models instead of a self-hosted GPU. Only the generator and the
checker change; the state machine, human approval, audit log, watermark and C2PA stay the same.

> **Status:** live on 2026-12-12 ([results](../results/byteplus/README.md)): Seedream 4.5 pictures, reference-photo
> product consistency, Seed 2.0 Pro checking, and the whole queue with 2 workers. Seedream 5.x returned
> `SetLimitExceeded`, so the generator fell back to 4.5 by itself. **Seedance video has not run** against the live
> service; its code is tested against a fake server only.
>
> Production behaviour in `src/aigc/byteplus.py`: model fallback (`fallbacks` in `configs/byteplus.yaml`) on
> ModelNotOpen / SetLimitExceeded / closed endpoint, size raised to each model's minimum and scaled back, a spend
> cap per process (`max_usd_per_process`, or `AIGC_BYTEPLUS_MAX_USD`), no retry after a timeout (a second call
> could be billed), and video tasks saved before waiting so a restarted worker resumes instead of paying twice.

```mermaid
flowchart LR
  B[Turkish brief] --> S[State machine<br/>audit log]
  S --> G{Generator}
  G -- self-hosted --> C[ComfyUI: SDXL + LoRA]
  G -- BytePlus --> D[Seedream]
  C --> Q{Checker}
  D --> Q
  Q -- self-hosted --> V[Qwen2.5-VL]
  Q -- BytePlus --> E[Seed vision]
  V --> H[Person approves]
  E --> H
  H --> X[Watermark + C2PA]
  X -.-> F[Seedance video]
```

## What maps to what

| Job | Self-hosted | BytePlus | Code |
|---|---|---|---|
| Image | SDXL / FLUX | Seedream 5.0 flash | `SeedreamGenerator` |
| Keep the product the same | Brand LoRA (training) | Reference photo (no training) | `references=` |
| Image editing | - | Seedream 5.0 pro | `ArkClient.image` |
| Video | Stable Video Diffusion | Seedance 2.0 mini | `ArkClient.start_video` |
| Checking | Qwen2.5-VL | Seed 2.0 pro | `SeedInspector` |

Model IDs and prices are in [configs/byteplus.yaml](../configs/byteplus.yaml), with source and date.

## Use it

```bash
export ARK_API_KEY=...                                          # never commit it
python scripts/byteplus_demo.py image "Kahvaltı masasında fincan"          # dry run: prints the request
python scripts/byteplus_demo.py image "Kahvaltı masasında fincan" --live   # one image, about 0.02 USD
python scripts/run_brief.py "..." --by "Ad Soyad" --backend byteplus       # the whole pipeline
```

## What changes for a customer

| | Self-hosted | BytePlus |
|---|---|---|
| Time to first image | Set up GPU, train LoRA | Minutes |
| Same request, same picture | Yes: seed is recorded | **No**: Seedream takes no seed |
| Negative prompt, CFG, steps | Yes | No |
| Where the data goes | Your own server | BytePlus, Asia-Pacific endpoint |
| Cost | GPU by the hour | Per image |

## Integration details that matter

- **Result links expire after 24 hours**, so results are asked for inline or downloaded at once.
- **The visible "AI-generated" label is on by default.** We always set it explicitly.
- **Busy errors are retried; timeouts are not**, because a job that timed out here may still have been billed.
- **The key is not sent to the download server.** Photos lose their EXIF data, including GPS, before upload.
- **Real faces:** Seedance 2.0 and 2.5 do not accept uploaded reference images or videos with real human faces.
  The documented ways are authorised real-person assets or preset characters, used as `asset://<id>`. The
  reference does not say clearly whether this covers first frames, so this repo only sends product images.

## BytePlus-only version

[byteplus-aigc-studio](https://github.com/Alicanefee/byteplus-aigc-studio) runs this pipeline with no GPU at all
(Seed also does the checking) and adds a pre-shoot lookbook that keeps a person and changes what they wear.

Sources: [image API](https://docs.byteplus.com/docs/en/modelark/image-generation-api.md),
[video API](https://docs.byteplus.com/docs/en/modelark/create-video-generation-task-api.md),
[prices](https://docs.byteplus.com/docs/en/modelark/model-pricing.md), read 2026-12-11.
