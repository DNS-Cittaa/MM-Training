# Deploys frontend/server.py (the Vocal Biomarker Analysis demo) to
# Cloud Run. Build context MUST be the repo root (not frontend/), since
# the app imports backend.models.* — e.g.:
#
#   gcloud run deploy vocal-biomarker --source . --region <region> \
#     --memory 4Gi --cpu 2 --timeout 600 --min-instances 1 --concurrency 1
#
# See frontend/README.md "Deploy to Cloud Run" for the full explanation
# of those flags — Cloud Run's defaults (512Mi memory, 1 request
# timeout of 300s) are too small for this workload.

FROM python:3.12-slim

# ffmpeg: frontend/server.py shells out to it to normalize whatever
# format the browser/upload sends (webm/opus, m4a, ...) to 16kHz WAV.
# build-essential: webrtcvad is a C extension; not every platform has a
# prebuilt wheel, so a compiler needs to be available as a fallback.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies before copying source so this layer is cached
# across rebuilds that only change application code.
COPY backend/requirements-frontend.txt backend/requirements-frontend.txt
COPY frontend/requirements.txt frontend/requirements.txt
RUN pip install --no-cache-dir \
    -r backend/requirements-frontend.txt \
    -r frontend/requirements.txt

# Only the two folders the frontend actually needs. Deliberately never
# `COPY . .` — testing/ holds a real .env with API keys, a multi-GB
# .venv, and heavy deps (tensorflow, funasr) this image doesn't use.
COPY backend/models backend/models
COPY frontend frontend

# Smaller/faster Whisper checkpoint for responsiveness under Cloud
# Run's resource limits — override if you provision more CPU/memory.
ENV WHISPER_MODEL=tiny
# Model downloads (Kintsugi, Spectra-AASIST3, Whisper, sentiment model)
# cache here on first use. Cloud Run's container filesystem is a
# writable in-memory overlay, so this works, but isn't preserved across
# a cold start — see frontend/README.md for why baking weights into the
# image is the recommended next step for production.
ENV HF_HOME=/tmp/cache/huggingface
ENV XDG_CACHE_HOME=/tmp/cache

EXPOSE 8080

# Shell form (not exec-array form) so $PORT actually gets substituted —
# Cloud Run injects PORT and requires the container to listen on it.
CMD uvicorn server:app --app-dir frontend --host 0.0.0.0 --port ${PORT:-8080}
