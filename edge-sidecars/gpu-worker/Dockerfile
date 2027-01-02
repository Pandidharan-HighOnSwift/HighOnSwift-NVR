# GPU inference worker for RunPod. No Frigate, UI or s6-overlay.
# Build from edge-sidecars/, so the plate rules come from the analytics engine:
#   docker build -f gpu-worker/Dockerfile -t highonswift-gpu-worker .
FROM python:3.11-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY gpu-worker/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY gpu-worker/models.py gpu-worker/server.py gpu-worker/semantic_embedder.py \
    analytics-engine/anpr.py ./

# the last two let the NVIDIA container runtime hand over the GPU and its driver
ENV MODELS_DIR=/workspace/models \
    PYTHONUNBUFFERED=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

EXPOSE 8000
CMD ["uvicorn", "server:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
