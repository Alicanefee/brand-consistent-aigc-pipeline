# One file, two images:
#   api  small, no GPU: the API, and workers in mock mode
#   gpu  the real worker: SDXL and the checker on one NVIDIA GPU
FROM python:3.11-slim AS base
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --create-home app && mkdir /data && chown app /data
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 AIGC_JSON_LOGS=1
WORKDIR /app

FROM base AS api
# the watermark library needs torch; the CPU build keeps the image small
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[api,queue,governance]"
COPY configs ./configs
COPY workflows ./workflows
USER app
# runs/, outputs/ and certs/ are created here: mount a volume
WORKDIR /data
EXPOSE 8000
CMD ["uvicorn", "aigc.api:app", "--host", "0.0.0.0", "--port", "8000"]

FROM api AS kserve
# the generator as a KServe predictor; AIGC_BACKEND=mock here (CI), a GPU image would use diffusers
USER root
WORKDIR /app
RUN pip install --no-cache-dir -e ".[kserve]"
WORKDIR /data
USER app
EXPOSE 8080
CMD ["python", "-m", "aigc.kserve_model"]

FROM base AS gpu
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir torch && pip install --no-cache-dir -e ".[api,queue,governance,gpu]"
COPY configs ./configs
COPY workflows ./workflows
# mount as volumes: model files are gigabytes, reference pictures belong to the brand
# MALLOC_...: SDXL moves between GPU and main memory; without it, freed memory is not given back
ENV HF_HOME=/models MALLOC_MMAP_THRESHOLD_=65536
RUN mkdir -p /models /app/data/reference && chown -R app /models /app/data
USER app
WORKDIR /data
CMD ["python", "-m", "aigc.worker"]
