"""Tests for the measuring and data scripts (no GPU)."""
import csv
import json

import prepare_dataset
import pytest
import qa_agreement
import render_benchmark as rb
from PIL import Image

from aigc.config import ROOT, load_yaml

ROW = dict(date="2026-01-01", gpu="Tesla T4", gpu_gb="15.8", label="SDXL baseline", dtype="float16", offload="False",
           size="1024", steps="30", batch="1", seed="1", runs="5", s_per_image_median="36.0", s_per_image_min="35",
           s_per_image_max="37", peak_vram_gb="9", status="ok", torch="x", diffusers="y")
NO_PRICE = {"gpus": {"Tesla T4": {"usd_per_hour": 1.0, "source": None, "date": None}}}
PRICE = {"gpus": {"Tesla T4": {"usd_per_hour": 1.0, "source": "example", "date": "2026-01-01"}}}


def test_published_benchmark_matches_the_csv():
    """Stops anyone typing numbers into BENCHMARK.md by hand."""
    expected = rb.render(rb.read_rows(), load_yaml("configs/pricing.yaml"))
    assert (ROOT / "docs" / "BENCHMARK.md").read_text(encoding="utf-8") == expected


def test_no_cost_without_a_dated_source():
    assert "no price set" in rb.render([ROW], NO_PRICE)
    assert "| 10.00 |" in rb.render([ROW], PRICE)  # 36 s x 1000 / 3600 x 1 USD


def test_out_of_memory_is_shown_not_hidden():
    assert "**out of GPU memory**" in rb.render([{**ROW, "status": "out of GPU memory"}], NO_PRICE)


def test_newest_measurement_wins():
    text = rb.render([ROW, {**ROW, "s_per_image_median": "20.0"}], NO_PRICE)
    assert "20.00" in text and "36.00" not in text


@pytest.fixture
def photos(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    rows = []
    for i in range(20):
        Image.new("RGB", (80, 60), (i, 0, 0)).save(raw / f"{i:02d}.jpg")
        rows.append(dict(file=f"{i:02d}.jpg", license="own", author="", source_url="", caption="on a table"))

    def write(rows):
        with (tmp_path / "l.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, ["file", "license", "author", "source_url", "caption"])
            w.writeheader()
            w.writerows(rows)
        return raw, tmp_path / "l.csv"
    return rows, write


def test_dataset_split(photos, tmp_path):
    rows, write = photos
    assert prepare_dataset.prepare(*write(rows), tmp_path / "out", size=32) == (17, 3)
    meta = [json.loads(x) for x in (tmp_path / "out/train/metadata.jsonl").read_text().splitlines()]
    assert len(meta) == 17 and "kmrl" in meta[0]["text"]
    hold = {p.name for p in (tmp_path / "out/holdout").glob("*.png")}
    assert not hold & {m["file_name"] for m in meta}
    prepare_dataset.prepare(*write(rows), tmp_path / "out", size=32)  # a second run must not duplicate rows
    assert len((tmp_path / "out/train/metadata.jsonl").read_text().splitlines()) == 17


@pytest.mark.parametrize("change", [{"license": "unknown"}, {"license": "CC-BY-4.0"}, {"license": "permission"},
                                    {"caption": ""}, {"file": "x.jpg"}])
def test_dataset_refuses_bad_records(photos, change):
    rows, write = photos
    rows[3].update(change)
    with pytest.raises(SystemExit):
        prepare_dataset.validate(*write(rows))


def test_dataset_accepts_owner_permission(photos):
    rows, write = photos
    rows[3].update(license="permission", author="the owner", source_url="https://example.com/p")
    assert len(prepare_dataset.validate(*write(rows))) == 20


def test_brand_rules_from_a_private_file(tmp_path, monkeypatch):
    from aigc.config import brand_rules
    f = tmp_path / "rules.yaml"
    f.write_text("brand: {name: x, trigger: zzz, product: bag}\n")
    monkeypatch.setenv("AIGC_BRAND_RULES", str(f))
    assert brand_rules()["brand"]["trigger"] == "zzz"
    monkeypatch.delenv("AIGC_BRAND_RULES")
    assert brand_rules()["brand"]["trigger"] == "kmrl"


def test_dataset_refuses_too_few(photos):
    rows, write = photos
    raw, table = write(rows)
    (raw / "00.jpg").unlink()
    with pytest.raises(SystemExit):
        prepare_dataset.validate(raw, table)


def test_agreement_counts():
    r = qa_agreement.compare([("reject", "accept"), ("reject", "reject"), ("accept", "accept"), ("accept", "reject")])
    assert r["agree"] == 2 and r["bad_images_let_through"] == "1 of 2" and r["good_images_blocked"] == "1 of 2"


def test_lora_summary_is_paired():
    pytest.importorskip("torch")
    from lora_eval import METRICS, summarise
    base = dict.fromkeys(METRICS, 0.5) | {"scene": "a", "seed": 1, "decision": "accept"}
    s = summarise([{**base, "lora": "off"}, {**base, "lora": "on", "clip_score": 0.6},
                   {**base, "lora": "on", "seed": 2}])  # the last has no partner
    assert s["clip_score"] == {"pairs": 1, "without_lora": 0.5, "with_lora": 0.6, "lora_better_in": 1}
