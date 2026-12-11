# Governance

## 1. Model licences

Licence fields read from the Hugging Face API on 2026-12-11. This is not legal advice; read the licence
before commercial use.

| Model | Used for | Licence | Commercial use |
|---|---|---|---|
| SDXL base 1.0 | images | CreativeML OpenRAIL++-M | Yes, with its use restrictions |
| FLUX.1-schnell | comparison | Apache-2.0 | Yes (download needs a login) |
| LCM-LoRA SDXL | fast mode | OpenRAIL++ | Yes, with its use restrictions |
| sdxl-vae-fp16-fix | fp16 decoding | MIT | Yes |
| Stable Video Diffusion XT | video | Stability community licence | Conditional: read its terms |
| Qwen2.5-VL-**7B** | checking | Apache-2.0 | Yes |
| CLIP ViT-L/14 | scoring | No licence field on the model page | Check first |
| Falconsai NSFW | safety | Apache-2.0 | Yes |

**Two models were rejected on licence, not quality:** Qwen2.5-VL-**3B** (research licence) and SDXL-Turbo
(non-commercial licence). In a customer project either would have been a problem found too late.

## 2. Training data

Every photo needs a licence record or the dataset script stops. See [data/LICENSES.md](../data/LICENSES.md).

## 3. Prompt blocklist

Real brands, famous people, protected characters and unsafe terms, in `configs/brand_rules.yaml`. It is
checked twice: on the brief, and on the finished prompt, because an LLM can add a name the brief did not have.

Known gaps: misspellings, Turkish suffixes without an apostrophe, and descriptions that avoid the name. The
list is a first filter; the image checks and a human come after it.

## 4. Human approval

The state machine has one path to export and it goes through a named person. An image that failed the
automatic check cannot be approved at all. With API keys switched on (`AIGC_API_KEYS`), the approver's name comes
from the key, not from the request, and a key that may only submit jobs cannot approve. A `service` key (n8n) may
pass on a person's name; the log then says `[via ...]`. Without keys, as in a local run, the name is self-declared.
There is no personal login (SSO) yet.

## 5. Audit log

Each run has a hash-chained `audit.jsonl`. Editing, reordering or removing a middle record is detected, and
a run with a broken log cannot continue. Limits: removing the last records needs the separately saved
`log_head` to be noticed, and someone able to rewrite the whole file can rebuild the chain.

## 6. Invisible watermark

Measured on CPU, 2026-12-11, on 10 **synthetic** 1024x1024 textures (`results/watermark_synthetic.csv`,
`scripts/watermark_test.py`), and on 7 **generated** SDXL images (`results/watermark_generated.csv`).

| Edit | `dwtDct` synthetic | `dwtDct` generated | `dwtDctSvd` synthetic | `dwtDctSvd` generated |
|---|---|---|---|---|
| none | 10/10 | **0/7** | 10/10 | 7/7 |
| JPEG quality 90 | 0/10 | 0/7 | 10/10 | 7/7 |
| JPEG quality 70 | 0/10 | 0/7 | 10/10 | 7/7 |
| JPEG quality 50 | 0/10 | 0/7 | 9/10 | 5/7 |
| resize to 50% and back | 10/10 | 0/7 | 10/10 | 7/7 |
| blur radius 2 | 0/10 | 0/7 | 10/10 | 7/7 |
| brightness +20% | 5/10 | 0/7 | 3/10 | **0/7** |
| resize to 50% (kept small) | 0/10 | 0/7 | 0/10 | 0/7 |
| crop 10% | 0/10 | 0/7 | 0/10 | 0/7 |
| rotate 2 degrees | 0/10 | 0/7 | 0/10 | 0/7 |

**Decision:** `dwtDctSvd`. The faster `dwtDct` could not be read from generated images even unedited.
`dwtDctSvd` survives JPEG but not a brightness change, resizing or cropping, so a missing watermark proves nothing.

## 7. C2PA content credentials

Exports carry a signed C2PA manifest that says the image was made by generative AI. It works (tests cover
signing, reading, and detecting a changed file), with two limits:

- The certificate is self-made, so validators report the file as valid but from an **untrusted** signer.
  A real deployment needs a certificate from a C2PA-trusted authority.
- Re-saving the image removes the manifest. The watermark survives that; this is why both are used.

Order matters: watermark first, then sign, because any later change breaks the signature.
