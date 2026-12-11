# Plainsight app and setup image (T28, D074). One image for the app and the one-off setup job.
# torch is the CUDA 12.8 build; it also runs on the CPU (docker-compose.cpu.yml).
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/models/hf_cache \
    PLAINSIGHT_HOST=0.0.0.0

WORKDIR /app

RUN pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
COPY requirements.txt .
RUN pip install -r requirements.txt

# Code and the small tracked inputs only; data/ and models/ are mounted at run time.
COPY app/ app/
COPY ingest/ ingest/
COPY retrieval/ retrieval/
COPY release/ release/

EXPOSE 8000
CMD ["python", "-m", "app.main"]
