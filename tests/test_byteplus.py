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


# ---- production behaviour: size, spend cap, fallback, resumable video --------------------------------------
def test_fit_size_raises_to_the_model_minimum():
    from aigc.byteplus import fit_size
    assert fit_size("seedream-4-5-251128", 1024, 1024) == (1920, 1920)
    w, h = fit_size("seedream-4-5-251128", 1024, 576)  # keeps the shape
    assert w * h >= 3686400 and abs(w / h - 1024 / 576) < 0.01
    assert fit_size("dola-seedream-5-0-flash-260915", 1024, 1024) == (1024, 1024)


def test_spend_cap_stops_before_the_call():
    c = client(B64)
    c.max_usd = 0.03
    c.image("dola-seedream-5-0-flash-260915", "p", 1024, 1024)  # 0.018
    with pytest.raises(ArkError) as e:
        c.image("dola-seedream-5-0-flash-260915", "p", 1024, 1024)
    assert e.value.code == "BudgetExceeded" and len(c.seen) == 1


PAUSED = (403, {"error": {"code": "SetLimitExceeded", "message": "paused"}})
BAD = (400, {"error": {"code": "InvalidParameter", "message": "bad prompt"}})


def test_generator_falls_back_and_returns_the_size_asked_for():
    c = client(PAUSED, B64)
    g = SeedreamGenerator(client=c, fallbacks=["dola-seedream-5-0-flash-260915", "seedream-4-5-251128"])
    im = g.generate(GenParams(prompt="cup", width=1024, height=1024))
    sent = [json.loads(r.content) for r in c.seen]
    assert [b["model"] for b in sent] == ["dola-seedream-5-0-flash-260915", "seedream-4-5-251128"]
    assert sent[1]["size"] == "1920x1920" and im.size == (1024, 1024)
    assert g.name == "byteplus:seedream-4-5-251128" and g.skipped == {"dola-seedream-5-0-flash-260915": "SetLimitExceeded"}
    g.generate(GenParams(prompt="cup", width=1024, height=1024))  # the paused model is not asked again
    assert json.loads(c.seen[-1].content)["model"] == "seedream-4-5-251128"


def test_generator_does_not_hide_other_errors():
    g = SeedreamGenerator(client=client(BAD), fallbacks=["a", "b"])
    with pytest.raises(ArkError) as e:
        g.generate(GenParams(prompt="cup", width=1024, height=1024))
    assert e.value.code == "InvalidParameter"


def test_video_resumes_the_saved_task(tmp_path):
    from aigc.byteplus import SeedanceAnimator
    frame = tmp_path / "f.png"
    Image.new("RGB", (64, 64)).save(frame)
    out = tmp_path / "v.mp4"
    out.with_suffix(".task.json").write_text(json.dumps({"model": "m", "task": "t1"}))
    c = client((200, {"id": "t1", "status": "succeeded", "content": {"video_url": "https://cdn.example/v.mp4"}}),
               b"video")
    r = SeedanceAnimator(client=c, models=["m"]).animate(frame, out, "steam rises")
    assert out.read_bytes() == b"video" and r["task"] == "t1"
    assert not any(req.method == "POST" for req in c.seen)  # no second paid task
    assert not out.with_suffix(".task.json").exists()


def test_video_falls_back_when_a_model_is_closed(tmp_path):
    from aigc.byteplus import SeedanceAnimator
    frame = tmp_path / "f.png"
    Image.new("RGB", (64, 64)).save(frame)
    closed = (404, {"error": {"code": "ModelNotOpen", "message": "not open"}})
    c = client(closed, (200, {"id": "t2"}),
               (200, {"id": "t2", "status": "succeeded", "content": {"video_url": "https://cdn.example/v.mp4"}}),
               b"video")
    r = SeedanceAnimator(client=c, models=["mini", "full"]).animate(frame, tmp_path / "v.mp4", "steam")
    assert r["model"] == "full" and r["task"] == "t2"
