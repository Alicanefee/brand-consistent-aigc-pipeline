# Evaluation report: Kumrel Kahve (sample brand)

> Kumrel Kahve is a fictional sample brand. Cells marked *not measured* are empty on purpose.

## 1. Need

A small e-commerce coffee brand makes campaign images by hand. It wants to send a short Turkish brief and get
back on-brand product images and a short video, with nothing published unless a person approves it.

## 2. Success criteria (set before measuring)

| # | Question | Target | Result |
|---|---|---|---|
| 1 | Does the LoRA make images look more like the product? | Better in at least 9 of 12 pairs | *not measured* |
| 2 | Do briefs reach approval without rework? | At least 70% within 3 attempts | *not measured* |
| 3 | Does the gate stop bad images? | Lets through at most 10% of images a person rejects | *not measured* |
| 4 | How fast is one image on a T4? | Under 60 s | *not measured* |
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

| Area | Where | Status |
|---|---|---|
| LoRA off/on | `results/lora/` | not measured |
| Speed and VRAM | [BENCHMARK.md](BENCHMARK.md) | not measured |
| Gate against a person | `scripts/qa_agreement.py` | not measured |
| Watermark survival | [GOVERNANCE.md](GOVERNANCE.md#6-invisible-watermark) | measured on synthetic images |

LoRA training settings (planned; record the actual ones): rank 16, alpha 16, learning rate 1e-4, 800 steps,
batch 1, 1024 px, min-SNR gamma 5.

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
prefer the images. Nothing has run under real load.

## 7. Next steps

Measure rows 1-4. Then: a hosted API as a second generator, approver login, object storage.
