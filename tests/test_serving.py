"""The other ways of serving the generator: KServe predictor and Ray Serve (mock models, no GPU)."""
import base64
import io

import pytest
from PIL import Image


def test_kserve_predictor_returns_one_png_per_instance(monkeypatch):
    pytest.importorskip("kserve")
    monkeypatch.setenv("AIGC_BACKEND", "mock")
    from aigc.kserve_model import AigcGenerator
    m = AigcGenerator()
    assert m.ready
    out = m.predict({"instances": [{"prompt": "a cup", "seed": 1, "width": 64, "height": 64},
                                   {"prompt": "a cup", "seed": 2, "width": 64, "height": 64}]})
    assert [p["seed"] for p in out["predictions"]] == [1, 2]
    image = Image.open(io.BytesIO(base64.b64decode(out["predictions"][0]["image_png_b64"])))
    assert image.size == (64, 64)


def test_kserve_predictor_refuses_an_unknown_backend(monkeypatch):
    pytest.importorskip("kserve")
    monkeypatch.setenv("AIGC_BACKEND", "byteplus")
    from aigc.kserve_model import AigcGenerator
    with pytest.raises(RuntimeError):
        AigcGenerator()


def test_vllm_inspector_sends_the_image_to_an_openai_style_api(monkeypatch):
    pytest.importorskip("torch")
    from aigc import models_gpu
    sent = {}

    class Reply(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout):
        import json
        sent["url"], sent["body"] = req.full_url, json.loads(req.data)
        return Reply(json.dumps({"choices": [{"message": {"content": "{}"}}]}).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    insp = models_gpu.VllmInspector.__new__(models_gpu.VllmInspector)  # skip loading CLIP
    insp.url, insp.model, insp.timeout = "http://vllm:8021", "m", 5
    assert insp.ask(Image.new("RGB", (2000, 1000)), "ok?") == "{}"
    assert sent["url"] == "http://vllm:8021/v1/chat/completions"
    content = sent["body"]["messages"][0]["content"]
    assert content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert sent["body"]["temperature"] == 0
