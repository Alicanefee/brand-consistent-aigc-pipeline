"""Seedream on the same scenes as the SDXL quality test, scored by the same checks. Costs about 1 USD.

    ARK_API_KEY=... python scripts/seedream_eval.py --out results/byteplus

A. Seedream 5.0 Flash, 4 scenes x 3 tries = 12 images: seconds, prompt match (CLIP), palette, the gate's decision
   (Seed 2.0 Pro checklist + local CLIP and NSFW). Seedream has no seed, so tries are just repeats.
B. Same product? One reference picture of the (fictional) cup is made first. Then 4 scenes x 2 with Seedream 5.0
   Pro, with and without that reference: CLIP similarity of each picture to the reference.
Images go to --images (not the repo); a small contact sheet goes to --out.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aigc.byteplus import ArkClient  # noqa: E402
from aigc.config import brand_rules, load_yaml  # noqa: E402
from aigc.models_gpu import SeedInspector, clip_image_embeddings  # noqa: E402
from aigc.vlm_qa import evaluate  # noqa: E402

JUDGE = ("Image 1 is the product. Is the cup in image 2 the same product: same body shape, same colour, same handle "
         "shape and material? Ignore the background and camera angle. Answer only JSON: "
         '{"same_shape": true/false, "same_colour": true/false, "same_handle": true/false, "score": 1-5}')
SCENES = ["on a rustic breakfast table", "on a tidy office desk", "by a window on a rainy day",
          "on a stone kitchen counter"]
CUP = "matte ceramic coffee cup, deep forest-green glaze, cream inner rim, thin walnut-brown handle"


def judge(client: ArkClient, model: str, reference: Path, image: Path) -> dict:
    """Seed looks at the reference and the picture side by side. Whole-picture CLIP similarity is misled by
    framing (a close-up of the wrong cup scores higher than a wide shot of the right one), so this is the
    main 'same product?' measure; CLIP is kept alongside it."""
    from aigc.vlm_qa import extract_json
    with Image.open(reference) as r, Image.open(image) as i:
        answer = extract_json(client.ask(model, JUDGE, [r.convert("RGB"), i.convert("RGB")]))
    keys = ("same_shape", "same_colour", "same_handle")
    return {**{k: bool(answer.get(k)) for k in keys}, "judge_score": int(answer.get("score", 0)),
            "same_product": all(bool(answer.get(k)) for k in keys)}


def sheet(paths: list[Path], out: Path, cols: int = 4, cell: int = 256) -> None:
    rows = (len(paths) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * cell, rows * cell), "white")
    for k, p in enumerate(paths):
        canvas.paste(Image.open(p).convert("RGB").resize((cell, cell)), ((k % cols) * cell, (k // cols) * cell))
    canvas.save(out, quality=85)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results/byteplus"))
    ap.add_argument("--images", type=Path, default=Path("outputs/seedream"))
    ap.add_argument("--model", help="model for part A (default: configs/byteplus.yaml image)")
    ap.add_argument("--ref-model", help="model for part B (default: configs/byteplus.yaml edit)")
    ap.add_argument("--size", type=int, default=1024, help="square side; Seedream 4.5 needs at least 1920")
    ap.add_argument("--rejudge", action="store_true",
                    help="no new images: re-score part B from --out/seedream_scores.csv and --images")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    a.images.mkdir(parents=True, exist_ok=True)
    cfg, brand = load_yaml("configs/byteplus.yaml"), brand_rules()
    flash, pro = a.model or cfg["defaults"]["image"], a.ref_model or cfg["defaults"]["edit"]
    size = a.size
    client = ArkClient(prices=cfg)
    inspector = SeedInspector(client=client)
    style = brand["style"]["positive"]
    rows: list[dict] = []

    def make(part, model, scene, k, prompt, refs=()):
        r = client.image(model, prompt, size, size, refs, watermark=False)
        tag = "A" if model == flash else "B"
        path = a.images / f"{part}_{tag}_{len(refs)}ref_{SCENES.index(scene) if scene in SCENES else 9}_{k}.png"
        r.image.save(path)
        row = dict(part=part, model=model, scene=scene, try_=k, references=len(refs), seconds=r.seconds,
                   list_price_usd=r.cost_usd, file=path.name, prompt=prompt)
        rows.append(row)
        print(part, model, scene, k, r.seconds, "s", flush=True)
        return row, path

    if a.rejudge:  # re-score saved pictures; nothing is generated or billed except the free judge calls
        with (a.out / "seedream_scores.csv").open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        for r in rows:
            r["references"], r["seconds"] = int(r["references"]), float(r["seconds"])
            r["list_price_usd"] = float(r["list_price_usd"]) if r.get("list_price_usd") else None
            for k in ("clip_score", "palette_coverage", "brand_score", "similarity_to_reference"):
                if r.get(k):
                    r[k] = float(r[k])
        ref_path = a.images / next(r["file"] for r in rows if r["part"] == "ref")
        flash, pro = rows[0]["model"], next(r["model"] for r in rows if r["part"] == "B")
    else:
        # A. Flash on the quality-test scenes
        for scene in SCENES:
            for k in range(3):
                row, path = make("A", flash, scene, k, f"photo of a {brand['brand']['product']} {scene}, {style}. "
                                                         "No text, no logo, no people.")
                q = evaluate(path, row["prompt"], brand, inspector)
                row |= dict(clip_score=q.clip_score, brand_score=q.brand_score, palette_coverage=q.palette_coverage,
                            decision=q.decision, reasons=";".join(q.reasons))

        # B. Same product with and without a reference picture
        ref_row, ref_path = make("ref", flash, "studio", 0, f"studio product photo of a {CUP}, plain light-grey "
                                                            "background, centred, soft light. No text, no logo.")
        reference = clip_image_embeddings([Image.open(ref_path)])
        for scene in SCENES:
            for k in range(2):
                for refs in ((), (ref_path,)):
                    text = f"photo of a {CUP} {scene}, {style}. No text, no logo, no people."
                    if refs:
                        text = f"Show the same cup as in image 1, keeping its shape, colour and handle. {text}"
                    row, path = make("B", pro, scene, k, text, refs)
                    row["similarity_to_reference"] = round(float(
                        (clip_image_embeddings([Image.open(path)]) @ reference.T)[0, 0]), 4)

    judge_model = cfg["defaults"]["vision"]
    for r in rows:
        if r["part"] == "B":
            r |= judge(client, judge_model, ref_path, a.images / r["file"])
    for r in rows:
        r.pop("prompt", None)
    a_rows = [r for r in rows if r["part"] == "A"]
    b_with = [r for r in rows if r["part"] == "B" and r["references"]]
    b_without = [r for r in rows if r["part"] == "B" and not r["references"]]
    pairs = list(zip(b_without, b_with))
    summary = {
        "date": datetime.now(timezone.utc).date().isoformat(),
        "size": f"{size}x{size}",
        "A_generate": {"model": flash, "images": len(a_rows),
                    "s_per_image_median": statistics.median(r["seconds"] for r in a_rows),
                    "s_per_image_max": max(r["seconds"] for r in a_rows),
                    "accepted_by_check": sum(r["decision"] == "accept" for r in a_rows),
                    "clip_score_mean": round(statistics.mean(r["clip_score"] for r in a_rows), 4),
                    "palette_coverage_mean": round(statistics.mean(r["palette_coverage"] for r in a_rows), 4)},
        "B_reference": {"model": pro, "pairs": len(pairs),
                            "similarity_without_reference": round(statistics.mean(
                                r["similarity_to_reference"] for r in b_without), 4),
                            "similarity_with_reference": round(statistics.mean(
                                r["similarity_to_reference"] for r in b_with), 4),
                            "clip_reference_better_in": sum(
                                w["similarity_to_reference"] > wo["similarity_to_reference"] for wo, w in pairs),
                            "judge": "Seed 2.0 Pro sees the reference and the picture side by side",
                            "same_product_without": sum(r["same_product"] for r in b_without),
                            "same_product_with": sum(r["same_product"] for r in b_with),
                            "same_handle_without": sum(r["same_handle"] for r in b_without),
                            "same_handle_with": sum(r["same_handle"] for r in b_with),
                            "judge_score_mean_without": round(statistics.mean(r["judge_score"] for r in b_without), 2),
                            "judge_score_mean_with": round(statistics.mean(r["judge_score"] for r in b_with), 2),
                            "s_per_image_median_without": statistics.median(r["seconds"] for r in b_without),
                            "s_per_image_median_with": statistics.median(r["seconds"] for r in b_with)},
        "list_price_usd_total": round(sum(r["list_price_usd"] or 0 for r in rows), 3),
        "unpriced_images": sum(r["list_price_usd"] is None for r in rows),
    }
    with (a.out / "seedream_scores.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    (a.out / "seedream_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sheet([a.images / r["file"] for r in a_rows], a.out / "seedream_generate_sheet.jpg")
    sheet([ref_path] + [a.images / r["file"] for r in b_without + b_with], a.out / "seedream_reference_sheet.jpg")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
