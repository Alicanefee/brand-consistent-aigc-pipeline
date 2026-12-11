"""Writes notebooks/*.ipynb (Colab). Edit here, then run it again."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "notebooks"

SETUP = r"""
# 1) Runtime > Change runtime type > GPU. 2) Run this cell.
# Results are copied to Google Drive, because Colab deletes everything when it disconnects.
import os, shutil, subprocess
from google.colab import drive
drive.mount('/content/drive')
DRIVE = '/content/drive/MyDrive/aigc'
os.makedirs(DRIVE, exist_ok=True)
REPO = '/content/brand-consistent-aigc-pipeline'
if not os.path.exists(REPO):
    if os.path.exists(f'{DRIVE}/repo.zip'):   # repo not on GitHub yet: zip the folder, upload it as aigc/repo.zip
        shutil.unpack_archive(f'{DRIVE}/repo.zip', '/content')
    else:
        subprocess.run(['git', 'clone', 'https://github.com/Alicanefee/brand-consistent-aigc-pipeline', REPO], check=True)
%cd $REPO
!pip install -q -e ".[api,governance,gpu]"
!nvidia-smi --query-gpu=name,memory.total --format=csv
""".strip()

SAVE = r"""
# Keep the results.
for folder in ('results', 'outputs', 'runs'):
    if os.path.exists(folder):
        shutil.copytree(folder, f'{DRIVE}/{folder}', dirs_exist_ok=True)
print(os.listdir(DRIVE))
""".strip()

COMFY = r"""
# Install ComfyUI and the SDXL file (about 7 GB), then start it in the background.
%cd /content
!test -d ComfyUI || git clone -q --depth 1 --branch v0.48.0 https://github.com/Comfy-Org/ComfyUI
!pip install -q -r ComfyUI/requirements.txt
!hf download stabilityai/stable-diffusion-xl-base-1.0 sd_xl_base_1.0.safetensors --local-dir ComfyUI/models/checkpoints
lora = f'{DRIVE}/lora/pytorch_lora_weights_kohya.safetensors'
if os.path.exists(lora):
    shutil.copy(lora, 'ComfyUI/models/loras/kumrel_lora.safetensors')
else:
    print('No brand LoRA yet (notebook 02): use workflow sdxl_base.json')
import sys, time, urllib.request
# --reserve-vram leaves room on the card for Qwen2.5-VL
comfy = subprocess.Popen([sys.executable, 'main.py', '--port', '8188', '--reserve-vram', '7'], cwd='ComfyUI',
                         stdout=open('/content/comfy.log', 'w'), stderr=subprocess.STDOUT)
for _ in range(120):
    try:
        urllib.request.urlopen('http://127.0.0.1:8188/system_stats'); print('ComfyUI is up'); break
    except Exception:
        time.sleep(2)
else:
    print(open('/content/comfy.log').read()[-3000:])
%cd $REPO
""".strip()

NOTEBOOKS = {
    "01_generate": ("# 01 - Image generation: diffusers and ComfyUI\nModule A. The same prompt through both routes.\n\n"
                    "**Note:** the two routes do not give the same picture for the same seed. "
                    "They create the starting noise differently. What is reproducible is each route with itself.", [
        ("## Route 1: diffusers", r"""
from aigc import prompts
from aigc.config import brand_rules, pipeline_config
from aigc.generators import DiffusersGenerator
from aigc.planner import plan
spec, how = plan('Sonbahar kampanyası için sıcak, kahvaltı masasında fincan görseli')
params = prompts.build(spec, brand_rules(), pipeline_config()['generation'])
print(how, params.model_dump_json(indent=2))
g = DiffusersGenerator('sdxl')
os.makedirs('outputs', exist_ok=True)
image = g.generate(params); image.save('outputs/diffusers.png'); image.resize((512, 512))
"""),
        ("Same seed twice must give the same picture:", "print(g.generate(params).tobytes() == image.tobytes())"),
        ("What CFG does: same seed, three values. Look at saturation and how literally the prompt is followed.", r"""
from PIL import Image
row = [g.generate(params.model_copy(update={'cfg': c})).resize((384, 384)) for c in (2.0, 6.5, 14.0)]
strip = Image.new('RGB', (384 * 3, 384))
for i, im in enumerate(row): strip.paste(im, (384 * i, 0))
strip.save('outputs/cfg_2_6.5_14.png'); strip
"""),
        ("Free the GPU memory, then route 2: ComfyUI", "import gc, torch\ndel g; gc.collect(); torch.cuda.empty_cache()"),
        (None, COMFY),
        (None, r"""
from aigc.comfy_client import ComfyClient, fill_workflow
c = ComfyClient()
wf = fill_workflow('workflows/sdxl_base.json', params)
for kind, data in c.progress(wf):             # live events over the WebSocket
    if kind in ('executing', 'progress'): print(kind, data.get('node'), data.get('value', ''))
image2 = c.images(c.wait(data['prompt_id']))[0]
image2.save('outputs/comfyui.png'); image2.resize((512, 512))
""")]),
    "02_lora_train": ("# 02 - Brand LoRA\nModule B. First put 20-40 photos in Drive `aigc/raw/` and their records in "
                      "`aigc/licenses.csv` (see `data/LICENSES.md`).\n\n**Note:** a LoRA adds a "
                      "small low-rank matrix B*A beside each frozen weight. Rank = its size. Strength is alpha/rank; this "
                      "script fixes alpha = rank, so strength 1.0 at training.", [
        ("## Prepare the photos (stops if any licence is missing)", r"""
!cp -r $DRIVE/raw/. data/raw/ && cp $DRIVE/licenses.csv data/licenses.csv
!python scripts/prepare_dataset.py
"""),
        ("## Train\nWrite down the values you used and the final loss in `docs/REPORT.md`.", r"""
!wget -q -nc https://raw.githubusercontent.com/huggingface/diffusers/v0.43.0/examples/dreambooth/train_dreambooth_lora_sdxl.py
!pip install -q datasets tensorboard
!accelerate launch --num_processes 1 --mixed_precision fp16 train_dreambooth_lora_sdxl.py \
  --pretrained_model_name_or_path stabilityai/stable-diffusion-xl-base-1.0 \
  --pretrained_vae_model_name_or_path madebyollin/sdxl-vae-fp16-fix \
  --dataset_name data/lora/train --image_column image --caption_column text \
  --instance_prompt "photo of kmrl matte ceramic coffee cup" \
  --resolution 1024 --train_batch_size 1 --gradient_accumulation_steps 1 --gradient_checkpointing \
  --rank 16 --learning_rate 1e-4 --lr_scheduler constant --lr_warmup_steps 0 --snr_gamma 5.0 \
  --max_train_steps 800 --checkpointing_steps 400 --use_8bit_adam --mixed_precision fp16 \
  --seed 20261211 --output_kohya_format --output_dir outputs/lora
!mkdir -p $DRIVE/lora && cp outputs/lora/*.safetensors $DRIVE/lora/ && ls -la $DRIVE/lora
"""),
        ("## Measure: LoRA off and on, same prompts and seeds", r"""
!python scripts/lora_eval.py --lora outputs/lora/pytorch_lora_weights.safetensors
from PIL import Image
Image.open('results/lora/grid.jpg')
""")]),
    "03_img2vid": ("# 03 - Product video\nModule C. Stable Video Diffusion XT. Check its licence in `docs/GOVERNANCE.md`.", [
        ("Choose an exported image (notebook 04).", r"""
import glob
files = glob.glob('outputs/*.png') or glob.glob(f'{DRIVE}/outputs/*.png')
print(files)
SOURCE = files[0]
!python scripts/img2vid.py "$SOURCE"
"""),
        (None, "from IPython.display import Image as Show\nShow(sorted(glob.glob('outputs/*.gif'))[-1])")]),
    "04_vlm_qa": ("# 04 - VLM check and the agent loop\nModules D and E. Turkish brief -> prompt -> ComfyUI -> "
                  "Qwen2.5-VL -> retry -> **your** approval -> signed export.", [
        (None, COMFY),
        ("## Run one brief (needs notebook 02's LoRA; without it use `sdxl_base.json`)", r"""
from aigc.config import ROOT
from aigc.generators import ComfyGenerator
from aigc.models_gpu import QwenInspector
from aigc.orchestrator import Orchestrator
inspector = QwenInspector()
WORKFLOW = 'sdxl_lora.json' if os.path.exists(lora) else 'sdxl_base.json'
o = Orchestrator(ComfyGenerator(ROOT / 'workflows' / WORKFLOW), inspector, llm=inspector.complete)
s = o.run(o.start('Sonbahar kampanyası için sıcak, kahvaltı masasında fincan görseli', 'Ali Can Efe')['run_id'])
print(s['state'], s['attempts'], s.get('error'))
import json; print(json.dumps(s.get('report'), ensure_ascii=False, indent=2))
from PIL import Image
Image.open(f"runs/{s['run_id']}/{s['image']}").resize((512, 512))
"""),
        ("## Decide. Look at the picture first.", r"""
decision = input('approve / request_changes / reject: ')
s = o.decide(s['run_id'], decision, 'Ali Can Efe')
s = o.export(s['run_id']) if s['state'] == 'APPROVED' else o.run(s['run_id'])
for r in o.log(s['run_id']).verify(): print(r['seq'], r['ts'], r['actor'], r['event'], '->', r['to'])
"""),
        ("## Is the gate any good?\nMake 40 or more pictures, label them yourself before reading the reports, then run "
         "`python scripts/qa_agreement.py <folder>`. Until then the thresholds in `brand_rules.yaml` are guesses.", r"""
BRIEFS = ['Ofis masasında modern fincan', 'Sahilde yaz için enerjik fincan görseli', 'Kitap yanında sakin fincan',
          'Mutfakta lüks fincan']
import aigc.prompts as P
from aigc import planner, vlm_qa
os.makedirs('outputs/calibration', exist_ok=True)
n = 0
for brief in BRIEFS:
    spec = planner.plan_by_rules(brief)
    for k in range(10):
        p = P.build(spec, o.brand, o.cfg['generation'], seed_offset=1000 + k)
        f = f'outputs/calibration/{n:03d}.png'; n += 1
        o.generator.generate(p).save(f)
        rep = vlm_qa.evaluate(f, p.prompt, o.brand, inspector)
        open(f.replace('.png', '_qa.json'), 'w').write(rep.model_dump_json(indent=2))
""")]),
    "05_benchmark": ("# 05 - Benchmark\nModule F. Run once on a T4 and once on an A100: rows add up in the CSV.\n\n"
                     "FLUX needs a Hugging Face login (accept its terms on the model page first). On a free T4 it may "
                     "run out of memory. That is recorded as a result.", [
        ("Continue from earlier measurements, if there are any", r"""
if os.path.exists(f'{DRIVE}/results/benchmark.csv'):
    os.makedirs('results', exist_ok=True); shutil.copy(f'{DRIVE}/results/benchmark.csv', 'results/benchmark.csv')
"""),
        (None, "!python scripts/benchmark.py --group sdxl --save-images outputs/benchmark\n"
               "!python scripts/benchmark.py --group lcm --save-images outputs/benchmark"),
        (None, "from huggingface_hub import login\nlogin()\n"
               "!python scripts/benchmark.py --group flux --save-images outputs/benchmark"),
        ("Fill in `configs/pricing.yaml` (price + source + date), then build the table:",
         "!python scripts/render_benchmark.py && cat docs/BENCHMARK.md\n!cp docs/BENCHMARK.md $DRIVE/")]),
}


def cell(kind, text):
    c = {"cell_type": kind, "metadata": {}, "source": text.strip().splitlines(keepends=True)}
    return c | ({"execution_count": None, "outputs": []} if kind == "code" else {})


OUT.mkdir(exist_ok=True)
for name, (intro, steps) in NOTEBOOKS.items():
    cells = [cell("markdown", intro), cell("code", SETUP)]
    for text, code in steps:
        if text:
            cells.append(cell("markdown", text))
        cells.append(cell("code", code))
    cells.append(cell("code", SAVE))
    for i, c in enumerate(cells):
        c["id"] = f"c{i}"
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "nbformat": 4, "nbformat_minor": 5}
    (OUT / f"{name}.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
