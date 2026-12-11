# Training photo licences

The record for each photo is one row in `licenses.csv`. `scripts/prepare_dataset.py` refuses to build the
training set if a photo has no row, or its licence is not on the list below.

| Column | Meaning |
|---|---|
| `file` | File name in `data/raw/` |
| `license` | `own`, `CC0-1.0`, `CC-BY-4.0` or `public-domain` |
| `author`, `source_url` | Required unless the licence is `own` |
| `caption` | What is around the product, in English: `on a wooden table, side view, morning light` |

**Photo advice.** Use one plain cup with no logo, 25-30 photos. Vary the background, angle, distance and light;
keep the cup the same. Describe in the caption everything that should NOT become part of the cup: what you
leave out of the captions is what the LoRA learns as "the brand".

The photos themselves are not in Git. EXIF data, including GPS position, is removed from the training copies.

**Status: no photos collected yet.** The measured LoRA used 30 3D renders made by `scripts/render_product.py`
(licence: own), because the sample brand's cup does not exist.
