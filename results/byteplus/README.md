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

## Not run, and why

| Part | State |
|---|---|
| Seedream 5.0 (image) | Activated (Flash and Pro), but **no image made**: in Free Credits Only Mode it has no free allowance, so the call is refused (`SetLimitExceeded`). Turning that mode off is permanent for the account and moves it to pay-as-you-go; not done without the owner's decision. |
| Seedance 2.0 / 2.5 (video) | **Not activated**: BytePlus requires a prepaid plan of at least 30 USD for video models. |
| Queue + workers with `AIGC_BACKEND=byteplus` | Waits on Seedream. |

When they run, the model IDs, prices and request code are ready (`configs/byteplus.yaml`, `src/aigc/byteplus.py`,
`scripts/byteplus_demo.py`).
