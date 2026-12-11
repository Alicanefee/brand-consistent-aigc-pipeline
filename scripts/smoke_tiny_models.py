"""Check that the diffusers/transformers calls work, with tiny random models on CPU.

The pictures are noise. This proves the code runs, and nothing about quality or speed.
"""
from PIL import Image

from aigc.generators import DiffusersGenerator
from aigc.models_gpu import QwenInspector, clip_image_embeddings
from aigc.schemas import GenParams

p = GenParams(prompt="a cup", negative="text", width=64, height=64, steps=2)
for kind, model in [("sdxl", "hf-internal-testing/tiny-sdxl-pipe"),
                    ("sdxl-lcm", "hf-internal-testing/tiny-sdxl-pipe"),
                    ("flux-schnell", "hf-internal-testing/tiny-flux-pipe")]:
    try:
        g = DiffusersGenerator(kind, model_id=model)
        a, b = g.generate(p), g.generate(p)
        print("ok  ", kind, g.dtype, a.size, "same seed same image:", a.tobytes() == b.tobytes(),
              "batch:", len(g.generate_batch(p, 2)))
    except Exception as exc:
        print("FAIL", kind, type(exc).__name__, str(exc)[:300])
try:
    DiffusersGenerator("sdxl", model_id="hf-internal-testing/tiny-sdxl-pipe", attention="eager").generate(p)
    print("ok   sdxl eager attention")
except Exception as exc:
    print("FAIL eager", type(exc).__name__, str(exc)[:300])

CLIP = "hf-internal-testing/tiny-random-CLIPModel"
im = Image.new("RGB", (64, 64), "brown")
try:
    print("ok   clip image", tuple(clip_image_embeddings([im, im], CLIP).shape))
except Exception as exc:
    print("FAIL clip image", type(exc).__name__, str(exc)[:300])
try:
    q = QwenInspector(vlm_id="trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration",
                      clip_id=CLIP, four_bit=False)
    print("ok   vlm", repr(q.ask(im.resize((256, 256)), "hi"))[:40], "| clip", round(q.clip_score(im, "cup"), 3),
          "| nsfw", round(q.nsfw_score(im), 4), "| text", repr(q.complete("s", "u"))[:30])
except Exception as exc:
    print("FAIL qwen", type(exc).__name__, str(exc)[:400])
