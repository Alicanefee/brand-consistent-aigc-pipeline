"""Time FLUX.1-schnell with its two large parts stored in 4 bits, so that it fits on a 24 GB card.

    python scripts/flux_4bit.py      # needs HF_TOKEN with access to the model
"""
import statistics
import time

import torch
from diffusers import FluxPipeline, PipelineQuantizationConfig

SEED = 20261211
PROMPT = "photo of a matte ceramic coffee cup on a wooden table, warm natural light"

quant = PipelineQuantizationConfig(
    quant_backend="bitsandbytes_4bit",
    quant_kwargs={"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": torch.bfloat16},
    components_to_quantize=["transformer", "text_encoder_2"])
t = time.perf_counter()
pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-schnell", quantization_config=quant,
                                    torch_dtype=torch.bfloat16).to("cuda")
print("load", round(time.perf_counter() - t, 1), "s")


def shot(seed: int, size: int) -> float:
    start = time.perf_counter()
    pipe(prompt=PROMPT, width=size, height=size, num_inference_steps=4, guidance_scale=0.0,
         max_sequence_length=256, generator=torch.Generator("cpu").manual_seed(seed))
    torch.cuda.synchronize()
    return time.perf_counter() - start


print("first call", round(shot(SEED, 1024), 2), "s")
torch.cuda.reset_peak_memory_stats()
for size in (1024, 768):
    times = [shot(SEED + 100 * i, size) for i in range(3)]
    print(size, "median", round(statistics.median(times), 3), "min", round(min(times), 3), "max", round(max(times), 3),
          "peak GB so far", round(torch.cuda.max_memory_reserved() / 1e9, 2))
