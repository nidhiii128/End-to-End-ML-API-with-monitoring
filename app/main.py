"""
Sentiment Analysis API
======================
FastAPI application exposing DistilBERT-based sentiment inference
with full prediction logging and monitoring endpoints.

Endpoints
---------
POST /predict          - Classify a single text
POST /predict/batch    - Classify up to 32 texts in one call
GET  /health           - Liveness + quick metrics
GET  /metrics          - Detailed aggregate metrics
GET  /metrics/history  - Per-hour volume + drift over last N hours
GET  /metrics/histogram - Confidence score distribution
GET  /predictions      - Paginated prediction log
"""

import time
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.model import load_model, predict_one, predict_batch, MODEL_VERSION
from app.database import (
    init_db,
    log_prediction,
    get_total_count,
    get_metrics_summary,
    get_recent_predictions,
    get_hourly_volume,
    get_confidence_histogram,
)
from app.schemas import (
    PredictRequest,
    PredictResponse,
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    MetricsSummary,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

APP_START = time.time()


# ---------------------------------------------------------------------------
# Lifespan — warm up model + DB at startup
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=== Startup: initialising DB and warming up model ===")
    init_db()
    load_model()          # blocks until model is downloaded + loaded
    logger.info("=== Ready to serve ===")
    yield
    logger.info("=== Shutdown ===")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Sentiment Analysis API",
    description=(
        "Production-ready sentiment classification API powered by "
        "DistilBERT (SST-2). Includes prediction logging, latency tracking, "
        "and model monitoring endpoints."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.post(
    "/predict",
    response_model=PredictResponse,
    summary="Classify a single text",
    tags=["Inference"],
)
def predict(req: PredictRequest):
    try:
        result = predict_one(req.text)
    except Exception as e:
        logger.exception("Inference failed")
        raise HTTPException(status_code=500, detail=str(e))

    prediction_id = log_prediction(
        text=req.text,
        label=result["label"],
        score=result["score"],
        latency_ms=result["latency_ms"],
        model_version=req.model_version,
    )

    logger.info(
        f"prediction_id={prediction_id} label={result['label']} "
        f"score={result['score']:.4f} latency={result['latency_ms']:.1f}ms"
    )

    return PredictResponse(
        text=req.text,
        label=result["label"],
        score=result["score"],
        latency_ms=result["latency_ms"],
        model_version=req.model_version,
        prediction_id=prediction_id,
    )


@app.post(
    "/predict/batch",
    response_model=BatchPredictResponse,
    summary="Classify up to 32 texts in one call",
    tags=["Inference"],
)
def predict_batch_endpoint(req: BatchPredictRequest):
    if len(req.texts) > 32:
        raise HTTPException(status_code=400, detail="Max 32 texts per batch")

    start = time.perf_counter()
    try:
        results = predict_batch(req.texts)
    except Exception as e:
        logger.exception("Batch inference failed")
        raise HTTPException(status_code=500, detail=str(e))
    total_ms = (time.perf_counter() - start) * 1000

    responses = []
    for text, result in zip(req.texts, results):
        pid = log_prediction(
            text=text,
            label=result["label"],
            score=result["score"],
            latency_ms=result["latency_ms"],
            model_version=req.model_version,
        )
        responses.append(
            PredictResponse(
                text=text,
                label=result["label"],
                score=result["score"],
                latency_ms=result["latency_ms"],
                model_version=req.model_version,
                prediction_id=pid,
            )
        )

    return BatchPredictResponse(results=responses, total_latency_ms=round(total_ms, 2))


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Liveness check + quick stats",
    tags=["Monitoring"],
)
def health():
    return HealthResponse(
        status="ok",
        model_loaded=True,
        total_predictions=get_total_count(),
        uptime_seconds=round(time.time() - APP_START, 1),
    )


@app.get(
    "/metrics",
    response_model=MetricsSummary,
    summary="Aggregate prediction metrics",
    tags=["Monitoring"],
)
def metrics():
    return MetricsSummary(**get_metrics_summary())


@app.get(
    "/metrics/history",
    summary="Per-hour prediction volume and drift over the last N hours",
    tags=["Monitoring"],
)
def metrics_history(hours: int = Query(default=24, ge=1, le=168)):
    return get_hourly_volume(hours=hours)


@app.get(
    "/metrics/histogram",
    summary="Confidence score distribution across all predictions",
    tags=["Monitoring"],
)
def metrics_histogram(bins: int = Query(default=10, ge=5, le=20)):
    return get_confidence_histogram(bins=bins)


@app.get(
    "/predictions",
    summary="Paginated log of raw predictions",
    tags=["Monitoring"],
)
def predictions_log(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    return get_recent_predictions(limit=limit, offset=offset)


@app.get("/", include_in_schema=False)
def root():
    return JSONResponse(
        {
            "message": "Sentiment Analysis API",
            "docs": "/docs",
            "health": "/health",
            "metrics": "/metrics",
        }
    )
