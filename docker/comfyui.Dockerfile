# ComfyUI as an API on an NVIDIA GPU server.
# STATUS: written, not yet built or run. Optional: the worker in docker/Dockerfile does not need it.
FROM pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime
ARG COMFY_REF=v0.48.0

RUN apt-get update && apt-get install -y --no-install-recommends git curl && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch ${COMFY_REF} https://github.com/Comfy-Org/ComfyUI /app
WORKDIR /app
# torch is already in the base image; leave it out so pip does not replace it
RUN grep -viE '^(torch|torchvision|torchaudio)([=<>~ ]|$)' requirements.txt > req.txt && pip install --no-cache-dir -r req.txt

RUN useradd -m comfy && chown -R comfy /app
USER comfy
EXPOSE 8188
HEALTHCHECK --start-period=60s CMD curl -fs http://127.0.0.1:8188/system_stats || exit 1
# 0.0.0.0 inside the container only. ComfyUI has no login: publish it as -p 127.0.0.1:8188:8188.
CMD ["python", "main.py", "--listen", "0.0.0.0", "--port", "8188"]
