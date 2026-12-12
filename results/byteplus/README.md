# BytePlus ModelArk, live (2026-12-12)

First live calls from the pipeline to BytePlus ModelArk (region ap-southeast). What ran, what did not, and why.

## The checker on Seed 2.0 Pro

`seed-2-0-pro-260328` with the pipeline's own checklist (`vlm_qa.observe`, the same question Qwen2.5-VL gets), on
16 **drawn** test images whose truth is known: cup or no cup, sales text or none. Not product photos: these test
speed and whether the answers can be trusted on easy cases. Script: [scripts/seed_check_bench.py](../../scripts/seed_check_bench.py).

| Reasoning | At once | Images/min | s per request (median) | Cup right | Text right | Failed |
|---|---|---|---|---|---|---|
| model default (on) | 1 | 3.3 | 17.8 | 16/16 | 16/16 | 0 |
| | 4 | 12.8 | 17.0 | 16/16 | 16/16 | 0 |
| | 8 | 22.7 | 18.1 | 16/16 | 16/16 | 0 |
| off, run 1 | 1 | 18.6 | 3.2 | 14/16 | 16/16 | 0 |
| | 4 | 66.0 | 3.4 | 15/16 | 16/16 | 0 |
| | 8 | **123.6** | 3.4 | 16/16 | 16/16 | 0 |
| off, run 2 | 1 | 16.0 | 3.2 | 14/16 | 16/16 | 0 |
| | 4 | 44.4 | 3.7 | 13/16 | 16/16 | 0 |
| | 8 | 111.0 | 3.2 | 16/16 | 16/16 | 0 |

- With its reasoning on, Seed was right every time but took ~18 s per image. Turning reasoning off made it about
  **5x faster**, and it then missed the cup in 0–3 of 16 images (the drawn cup is crude). Sales text was spotted
  every time either way. So the pipeline keeps the model's default; `SeedInspector(thinking=False)` is the fast option.
- No request failed at 8 at once (the account limit was not reached).
- For comparison, on a rented GPU Qwen2.5-VL-7B took 2.5–3.7 s per image and vLLM reached 187 images/min at 8 at
  once ([serving results](../serving/README.md)). Those were generated images, these are drawings: compare speed,
  not accuracy.
- Cost: **0 USD**. The account is in "Free Credits Only Mode", which uses only the free token allowance and pauses
  the model instead of billing.

## Seedream: images, same product, the whole service

The account's Seedream 5.0 Flash, 5.0 Pro and 5.5 were activated but paused by its Free Credits Only Mode
(`SetLimitExceeded`); **Seedream 4.5** (`seedream-4-5-251128`) answered, so these runs use it. It needs at least
3,686,400 pixels, so pictures are made at 1920 x 1920 and scaled to the size the pipeline asked for.

**Pictures and the gate** ([scripts/seedream_eval.py](../../scripts/seedream_eval.py), the 4 scenes of the SDXL
quality test, 3 tries each; [sheet](seedream_generate_sheet.jpg)):

| | Seedream 4.5 (BytePlus) | SDXL 30 steps, T4 (own GPU, for reference) | SDXL + LCM 4 steps, T4 |
|---|---|---|---|
| s per image (median) | **7.6** (max 11.3), 1920 px | 26.6, 1024 px | 5.7, 1024 px |
| Passed the gate | 12 / 12 | 12 / 12 | 12 / 12 |
| Prompt match (CLIP, mean) | 0.296 | 0.290 | 0.288 |
| Palette coverage (mean) | 0.94 | | |

Different checkers (Seed 2.0 Pro here, Qwen2.5-VL there) and different sizes: compare loosely.

**Same product?** A reference picture of a made-up cup (green, cream rim, square walnut handle) was made first;
then 4 scenes x 2, with and without that reference ([sheet](seedream_reference_sheet.jpg): reference, then 8 without,
then 8 with).

| | Without reference | With reference |
|---|---|---|
| Same product, judged by Seed 2.0 Pro side by side | 0 / 8 | **7 / 8** |
| Same handle | 0 / 8 | 7 / 8 |
| Judge score (1–5, mean) | 1.75 | **4.75** |
| Whole-picture CLIP similarity to the reference | 0.839 | 0.769 |
| s per image (median) | 9.1 | 11.3 |

Whole-picture CLIP points the wrong way here: without a reference Seedream drew a different cup (stick handle) in
close-ups framed like the reference, which CLIP likes; with it the right cup sits smaller in a wider scene. The side-
by-side judge matches what the sheet shows, so it is the measure used. The reference is how BytePlus replaces the
brand LoRA: no training, one picture per call.

**The whole service** ([scripts/byteplus_queue_test.py](../../scripts/byteplus_queue_test.py), [queue.json](queue.json)):
the real queue and Worker code, 2 workers, 4 Turkish briefs, Seedream for pictures, Seed for planning and checking,
no GPU. Redis was fakeredis in the same process (no Redis server on the test machine).

- 4 of 4 reached approval on the first attempt, 0 lost, 128.5 s (1.9 jobs/min). Pictures took 7.5–16 s; most of each
  job is the planner and the checker (Seed with reasoning on).
- The generator skipped the paused Seedream 5.0 Flash and 5.5 by itself and used 4.5.
- One run was approved and exported with the invisible watermark and C2PA; all audit logs verified.

## Not run, and why

| Part | State |
|---|---|
| Seedream 5.0 / 5.5 | Activated, paused by the account's Free Credits Only Mode. The code falls back to the next model in `configs/byteplus.yaml`. |
| Seedance (video) | **Not activated**: BytePlus asks for a prepaid plan of at least 30 USD for any video model. `SeedanceAnimator` is written and tested against a fake server: it falls back across models and saves the task id first, so a restarted worker picks the task up instead of paying twice. |
| Cost | Seedream 4.5 has no list price in the config yet. Everything here ran on the account's free allowance; the spend guard counted unpriced images at 0.05 USD. |
