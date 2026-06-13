# ---- Stage 1: dependency layer (cached) ----
FROM python:3.11-slim AS deps

WORKDIR /install
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/deps -r requirements.txt

# ---- Stage 2: runtime ----
FROM python:3.11-slim

# Pre-download HuggingFace model weights so container starts fast
ENV TRANSFORMERS_CACHE=/model_cache
ENV HF_HOME=/model_cache
ENV PYTHONUNBUFFERED=1
ENV DB_PATH=/data/predictions.db

# Copy installed packages from stage 1
COPY --from=deps /deps /usr/local

WORKDIR /app
COPY app/ ./app/

# Download model weights at build time (bakes them into the image layer)
RUN python -c "\
from transformers import pipeline; \
pipeline('text-classification', \
         model='distilbert-base-uncased-finetuned-sst-2-english', \
         device=-1)"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
