"""Real checking models (torch). Imported lazily so the rest runs without a GPU."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch
from PIL import Image

VLM_ID = "Qwen/Qwen2.5-VL-7B-Instruct"  # Apache-2.0. The 3B variant is research-only.
CLIP_ID = "openai/clip-vit-large-patch14"
NSFW_ID = "Falconsai/nsfw_image_detection"


class LocalScores:
    """CLIP prompt match and NSFW score. Both run on the CPU, which leaves VRAM free."""

    def __init__(self, clip_id: str = CLIP_ID, nsfw_id: str = NSFW_ID):
        from transformers import CLIPModel, CLIPProcessor, pipeline
        self.clip = CLIPModel.from_pretrained(clip_id).eval()
        self.clip_processor = CLIPProcessor.from_pretrained(clip_id)
        self._references: tuple = (None, None)
        self.nsfw = pipeline("image-classification", model=nsfw_id, device=-1)

    @torch.inference_mode()
    def clip_score(self, image: Image.Image, prompt: str) -> float:
        inputs = self.clip_processor(text=[prompt], images=image, return_tensors="pt",
                                     padding=True, truncation=True)
        out = self.clip(**inputs)
        return float(torch.nn.functional.cosine_similarity(out.image_embeds, out.text_embeds)[0])

    def reference_similarity(self, image: Image.Image, references: list[Path]) -> float:
        key = tuple((p, p.stat().st_mtime) for p in references)
        if self._references[0] != key:
            opened = [Image.open(p).convert("RGB") for p in references]
            self._references = (key, clip_image_embeddings(opened))
        return float((clip_image_embeddings([image]) @ self._references[1].T).mean())

    def nsfw_score(self, image: Image.Image) -> float:
        scores = {r["label"].lower(): r["score"] for r in self.nsfw(image)}
        return float(scores["nsfw"])  # KeyError -> the gate fails closed


class SeedInspector(LocalScores):
    """BytePlus Seed for the checklist; CLIP and NSFW stay local. Needs no GPU."""

    def __init__(self, client=None, model: str | None = None, thinking: bool | None = None, **kw):
        from .byteplus import ArkClient
        from .config import load_yaml
        super().__init__(**kw)
        self.client = client or ArkClient()
        self.model = model or load_yaml("configs/byteplus.yaml")["defaults"]["vision"]
        self.thinking = thinking  # None = model default (reasoning on); False is ~5x faster, see results/byteplus
        self.name = f"byteplus:{self.model}"

    def ask(self, image: Image.Image, question: str) -> str:
        return self.client.ask(self.model, question, [image], thinking=self.thinking)

    def complete(self, system: str, user: str) -> str:
        return self.client.ask(self.model, f"{system}\n\n{user}")


class QwenInspector(LocalScores):
    """Qwen2.5-VL for the checklist, CLIP for prompt match, a ViT classifier for NSFW."""

    def __init__(self, vlm_id: str = VLM_ID, clip_id: str = CLIP_ID, nsfw_id: str = NSFW_ID,
                 four_bit: bool = True):
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration
        super().__init__(clip_id, nsfw_id)
        self.name = vlm_id + (" (4-bit)" if four_bit else "")
        kwargs = {}
        if four_bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        self.vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            vlm_id, device_map="auto" if torch.cuda.is_available() else "cpu", dtype="auto", **kwargs).eval()
        self.processor = AutoProcessor.from_pretrained(vlm_id)

    def _chat(self, messages: list[dict], max_new_tokens: int = 400) -> str:
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(self.vlm.device)
        with torch.inference_mode():
            out = self.vlm.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(new, skip_special_tokens=True)[0]

    def ask(self, image: Image.Image, question: str) -> str:
        image = image.copy()
        image.thumbnail((768, 768))  # fewer image tokens: faster, less VRAM
        return self._chat([{"role": "user", "content": [
            {"type": "image", "image": image}, {"type": "text", "text": question}]}])

    def complete(self, system: str, user: str) -> str:
        """Text-only call, used as the planner LLM."""
        return self._chat([{"role": "system", "content": [{"type": "text", "text": system}]},
                           {"role": "user", "content": [{"type": "text", "text": user}]}])


class VllmInspector(LocalScores):
    """Qwen2.5-VL served by vLLM (OpenAI-compatible API); CLIP and NSFW stay local.

        vllm serve Qwen/Qwen2.5-VL-7B-Instruct --max-model-len 8192 --limit-mm-per-prompt '{"image": 1}'

    vLLM batches requests from many callers on one GPU, so several workers can share one checker.
    """

    def __init__(self, url: str | None = None, model: str = VLM_ID, timeout: float = 300, **kw):
        import os
        super().__init__(**kw)
        self.url = (url or os.environ.get("VLLM_URL", "http://127.0.0.1:8021")).rstrip("/")
        self.model, self.timeout, self.name = model, timeout, f"vllm:{model}"

    def _post(self, messages: list[dict], max_tokens: int = 400) -> str:
        import json
        import urllib.request
        body = json.dumps({"model": self.model, "messages": messages, "max_tokens": max_tokens,
                           "temperature": 0}).encode()
        req = urllib.request.Request(self.url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"]

    def ask(self, image: Image.Image, question: str) -> str:
        import base64
        import io
        image = image.convert("RGB").copy()
        image.thumbnail((768, 768))  # same size as QwenInspector, so the answers can be compared
        buf = io.BytesIO()
        image.save(buf, "JPEG", quality=92)
        data = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        return self._post([{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data}}, {"type": "text", "text": question}]}])

    def complete(self, system: str, user: str) -> str:
        return self._post([{"role": "system", "content": system}, {"role": "user", "content": user}])


@lru_cache(maxsize=1)
def _clip_vision(clip_id: str):
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
    return CLIPVisionModelWithProjection.from_pretrained(clip_id).eval(), CLIPImageProcessor.from_pretrained(clip_id)


@torch.inference_mode()
def clip_image_embeddings(images: list[Image.Image], clip_id: str = CLIP_ID) -> torch.Tensor:
    model, processor = _clip_vision(clip_id)
    embeds = [model(**processor(images=im.convert("RGB"), return_tensors="pt")).image_embeds for im in images]
    return torch.nn.functional.normalize(torch.cat(embeds), dim=-1)
