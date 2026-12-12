"""BytePlus client against a fake server: no key, no network, no cost."""
import base64
import io
import json

import httpx
import pytest
from PIL import Image

from aigc.byteplus import ArkClient, ArkError, SeedreamGenerator, data_uri, image_cost
from aigc.schemas import GenParams

KEY = "test-key-123"


def png():
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "red").save(buf, "PNG")
    return buf.getvalue()


def client(*answers):
    """Each answer is (status, json) or bytes; the last one repeats. Requests are kept in .seen."""
    seen, queue = [], list(answers)

    def handler(req):
        seen.append(req)
        a = queue.pop(0) if len(queue) > 1 else queue[0]
        return httpx.Response(200, content=a) if isinstance(a, bytes) else httpx.Response(a[0], json=a[1])
    c = ArkClient(KEY, transport=httpx.MockTransport(handler), sleep=lambda s: None)
    c.seen = seen
    return c


B64 = (200, {"data": [{"b64_json": base64.b64encode(png()).decode()}], "usage": {"generated_images": 1}})
URL = (200, {"data": [{"url": "https://storage.example/x.png"}]})


def test_key_is_required(monkeypatch):
    monkeypatch.delenv("ARK_API_KEY", raising=False)
    with pytest.raises(ArkError, match="ARK_API_KEY"):
        ArkClient()


def test_image_request():
    c = client(B64)
    r = c.image("m", "p", 1024, 1024, [Image.new("RGB", (9, 9)), Image.new("RGB", (9, 9))])
    assert r.image.size == (8, 8) and r.usage == {"generated_images": 1}
    req = c.seen[0]
    body = json.loads(req.content)
    assert str(req.url) == "https://ark.ap-southeast.bytepluses.com/api/v3/images/generations"
    assert body["size"] == "1024x1024" and body["watermark"] is True and len(body["image"]) == 2
    assert "seed" not in body


def test_key_is_not_sent_to_the_download_server():
    c = client(URL, png())
    c.image("m", "p", 1024, 1024)
    assert c.seen[0].headers["authorization"] == f"Bearer {KEY}"
    assert "authorization" not in c.seen[1].headers


def test_retry_on_busy_but_not_on_refusal():
    c = client((429, {}), (503, {}), B64)
    c.image("m", "p", 1024, 1024)
    assert len(c.seen) == 3
    c = client((400, {"error": {"code": "InputImageSensitiveContentDetected", "message": "no"}}))
    with pytest.raises(ArkError) as e:
        c.image("m", "p", 1024, 1024)
    assert e.value.code == "InputImageSensitiveContentDetected" and len(c.seen) == 1


def test_timeout_is_not_retried():
    calls = []

    def handler(req):
        calls.append(1)
        raise httpx.ReadTimeout("slow")
    c = ArkClient(KEY, transport=httpx.MockTransport(handler))
    with pytest.raises(httpx.ReadTimeout):
        c.image("m", "p", 1024, 1024)
    assert len(calls) == 1


def test_errors_do_not_reveal_the_key():
    with pytest.raises(ArkError) as e:
        client((401, {"error": {"code": "AuthenticationError", "message": "bad"}})).image("m", "p", 1024, 1024)
    assert KEY not in str(e.value)


def test_upload_drops_exif_and_shrinks():
    im = Image.new("RGB", (4000, 1000))
    exif = im.getexif()
    exif[0x010F] = "PhoneMaker"
    buf = io.BytesIO()
    im.save(buf, "JPEG", exif=exif)
    sent = Image.open(io.BytesIO(base64.b64decode(data_uri(Image.open(buf)).split(",")[1])))
    assert sent.size == (2048, 512) and not sent.getexif()


def test_video_journey():
    done = (200, {"status": "succeeded", "content": {"video_url": "https://s.example/v.mp4"}})
    c = client((200, {"id": "t1"}), (200, {"status": "running", "error": None}), done, b"video")
    task = c.start_video("m", "p", first_frame=Image.new("RGB", (400, 400)))
    assert c.wait_video(task)[0] == b"video"
    body = json.loads(c.seen[0].content)
    assert body["content"][1]["role"] == "first_frame" and body["duration"] == 5
    c = client((200, {"id": "t1"}))
    c.start_video("m", "p", asset_id="A1")
    assert json.loads(c.seen[0].content)["content"][1]["image_url"]["url"] == "asset://A1"


def test_failed_video():
    with pytest.raises(ArkError, match="Sensitive"):
        client((200, {"status": "failed", "error": {"code": "Sensitive", "message": "face"}})).wait_video("t")


def test_vision_answer_skips_reasoning():
    c = client((200, {"output": [{"type": "reasoning", "summary": [{"text": "hmm"}]},
                                 {"type": "message", "content": [{"type": "output_text", "text": "yes"}]}]}))
    assert c.ask("m", "q", [Image.new("RGB", (9, 9))]) == "yes"


def test_thinking_switch():
    answer = (200, {"output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}]})
    c = client(answer)
    c.ask("m", "q")
    c.ask("m", "q", thinking=False)
    first, second = (json.loads(r.content) for r in c.seen)
    assert "thinking" not in first  # model default unless asked
    assert second["thinking"] == {"type": "disabled"}


def test_prices():
    pro = "dola-seedream-5-0-pro-260628"
    assert image_cost(pro, 1024, 1024) == 0.045
    assert image_cost(pro, 1024, 1024, references=3) == 0.051  # the first reference is free
    assert image_cost(pro, 2048, 2048) == 0.09
    assert image_cost("unknown", 1024, 1024) is None


def test_seedream_prompt_drops_the_lora_word():
    g = SeedreamGenerator(client(B64), references=["a.png"], trigger="kmrl")
    text = g.prompt(GenParams(prompt="photo of kmrl matte cup"))
    assert "kmrl" not in text and "image 1" in text
