"""Watermark and C2PA tests. Skipped when the optional packages are not installed."""
import numpy as np
import pytest
from PIL import Image, ImageFilter

from aigc import governance as g


@pytest.fixture
def photo():
    """Textured stand-in for a photo (flat images cannot hold this watermark)."""
    rng = np.random.default_rng(0)
    noise = Image.fromarray(rng.integers(40, 215, (64, 64, 3), dtype=np.uint8)).resize((512, 512), Image.BICUBIC)
    return noise.filter(ImageFilter.GaussianBlur(2))


def test_watermark_round_trip(photo):
    pytest.importorskip("imwatermark")
    assert g.read_watermark(g.add_watermark(photo)) == g.WATERMARK
    assert g.read_watermark(photo) != g.WATERMARK


def test_c2pa_sign_read_and_tamper(photo, tmp_path):
    pytest.importorskip("c2pa")
    src, out = tmp_path / "a.png", tmp_path / "b.png"
    photo.save(src)
    assert g.read_c2pa(src) is None
    g.sign_c2pa(src, out, model="test-model", certs=tmp_path / "certs")
    r = g.read_c2pa(out)
    assert r["state"] == "Valid", r["problems"]  # valid, though not from a trusted issuer
    assert "trainedAlgorithmicMedia" in str(r["manifest"])
    data = bytearray(out.read_bytes())
    data[-200] ^= 0xFF  # change pixel data after signing
    out.write_bytes(data)
    assert g.read_c2pa(out)["state"] == "Invalid"


def test_resaving_removes_c2pa_but_not_watermark(photo, tmp_path):
    pytest.importorskip("c2pa")
    pytest.importorskip("imwatermark")
    src, out, again = tmp_path / "a.png", tmp_path / "b.png", tmp_path / "c.png"
    g.add_watermark(photo).save(src)
    g.sign_c2pa(src, out, model="m", certs=tmp_path / "certs")
    Image.open(out).convert("RGB").save(again)
    assert g.read_c2pa(again) is None
    assert g.read_watermark(Image.open(again)) == g.WATERMARK
