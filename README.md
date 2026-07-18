# Sentiment Analysis API — Production ML Service

> End-to-end ML API with live monitoring dashboard. Built for real-world deployment, not just demo notebooks.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                      Client / curl                       │
└────────────────────────┬────────────────────────────────┘
                         │ HTTP
                         ▼
┌─────────────────────────────────────────────────────────┐
│              FastAPI  (port 8000)                        │
│                                                          │
│  POST /predict          → single inference               │
│  POST /predict/batch    → batched inference (≤32)        │
│  GET  /health           → liveness + uptime              │
│  GET  /metrics          → aggregate stats                │
│  GET  /metrics/history  → hourly volume + drift          │
│  GET  /metrics/histogram→ confidence distribution        │
│  GET  /predictions      → paginated log                  │
└────────┬─────────────────────┬───────────────────────────┘
         │                     │
         ▼                     ▼
┌─────────────────┐   ┌────────────────────────┐
│  DistilBERT     │   │  SQLite (predictions.db)│
│  (SST-2, CPU)   │   │  → persists every call  │
│  ~67M params    │   └──────────┬─────────────┘
└─────────────────┘              │ queries
                                 ▼
                    ┌────────────────────────────┐
                    │  Streamlit Dashboard (8501) │
                    │  - Volume per hour          │
                    │  - Positive ratio drift     │
                    │  - Latency trend            │
                    │  - Confidence histogram     │
                    │  - Recent predictions table │
                    └────────────────────────────┘
```

---

## Stack

| Layer | Technology |
|---|---|
| Model | `distilbert-base-uncased-finetuned-sst-2-english` (HuggingFace) |
| API | FastAPI + Uvicorn |
| Persistence | SQLite (zero-dependency, production-swap to Postgres easily) |
| Dashboard | Streamlit + Plotly |
| Containerisation | Docker + Docker Compose |
| Tests | pytest + FastAPI TestClient |

---

## Quickstart (Docker — recommended)

```bash
git clone https://github.com/nidhiii128/End-to-End-ML-API-with-monitoring.git
cd sentiment-ml-api

# Build and run both services
docker compose up --build

# API  → http://localhost:8000
# Docs → http://localhost:8000/docs
# Dashboard → http://localhost:8501
```

> **First run:** Docker builds the image and downloads model weights (~250 MB). Subsequent starts use the cache and are instant.

---

## Quickstart (local, no Docker)

```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate

pip install -r requirements.txt
pip install -r requirements.dashboard.txt

# Terminal 1 — API
uvicorn app.main:app --reload --port 8000

# Terminal 2 — Dashboard
API_BASE_URL=http://localhost:8000 streamlit run dashboard/app.py
```

---

## API Usage

### Single prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "This product is absolutely amazing!"}'
```

```json
{
  "text": "This product is absolutely amazing!",
  "label": "POSITIVE",
  "score": 0.999847,
  "latency_ms": 43.2,
  "model_version": "distilbert-sst2-v1",
  "prediction_id": 1
}
```

### Batch prediction

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["I love it!", "This is terrible", "Pretty decent"]}'
```

### Monitoring endpoints

```bash
curl http://localhost:8000/health
curl http://localhost:8000/metrics
curl "http://localhost:8000/metrics/history?hours=24"
curl "http://localhost:8000/metrics/histogram?bins=10"
curl "http://localhost:8000/predictions?limit=50&offset=0"
```

---

## Testing

```bash
pip install pytest httpx
pytest tests/ -v
```

Tests use `unittest.mock` to stub the HuggingFace model — no internet or GPU required in CI.

---

## Deploy to Render (free tier)

1. Push to GitHub
2. Create a new **Web Service** on [render.com](https://render.com)
3. Set:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
4. Add env var: `DB_PATH=/tmp/predictions.db`
5. Deploy. Dashboard can be a second Render service with `API_BASE_URL` pointing at the first.

---

## Monitoring concepts demonstrated

| Metric | Why it matters |
|---|---|
| **Confidence score distribution** | Sudden shift to low confidence = possible data drift |
| **Positive ratio over time** | Tracks label distribution drift (concept drift proxy) |
| **Avg latency per hour** | Detects performance degradation |
| **Prediction volume** | Anomaly detection (traffic spikes / drops) |

---

## Project structure

```
sentiment-ml-api/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI app + all routes
│   ├── model.py         # HuggingFace inference (cached at startup)
│   ├── database.py      # SQLite logging + metrics queries
│   └── schemas.py       # Pydantic request/response models
├── dashboard/
│   └── app.py           # Streamlit monitoring dashboard
├── tests/
│   └── test_api.py      # pytest unit + integration tests
├── Dockerfile           # API image (multi-stage)
├── Dockerfile.dashboard # Dashboard image
├── docker-compose.yml   # Runs both services together
├── requirements.txt
├── requirements.dashboard.txt
└── .env.example
```

---

## Performance (CPU, single worker)

| Input | Latency |
|---|---|
| Single short text | ~40–80 ms |
| Batch of 8 texts | ~120–200 ms total |

For lower latency: add `device=0` in `model.py` to use GPU, or quantize with `optimum`.

---

## Demo

<img width="1912" height="967" alt="Screenshot 2026-06-13 130604" src="https://github.com/user-attachments/assets/932dedaa-9cb6-44cd-8c83-ad8d0137bab5" />

<img width="1915" height="888" alt="Screenshot 2026-06-13 131707" src="https://github.com/user-attachments/assets/2dc4a54e-46c1-4817-b0c1-4143bfb7f22d" />

<img width="1894" height="892" alt="Screenshot 2026-06-13 131716" src="https://github.com/user-attachments/assets/21a05ddd-e22c-47d0-9b7a-d8530c553990" />


