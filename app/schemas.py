from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, description="Text to classify")
    model_version: str = Field(default="distilbert-sst2-v1", description="Model version tag")

    class Config:
        json_schema_extra = {
            "example": {
                "text": "This product is absolutely amazing, I love it!",
                "model_version": "distilbert-sst2-v1"
            }
        }


class PredictResponse(BaseModel):
    text: str
    label: str                    # POSITIVE / NEGATIVE
    score: float                  # confidence [0, 1]
    latency_ms: float
    model_version: str
    prediction_id: int


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=32)
    model_version: str = Field(default="distilbert-sst2-v1")


class BatchPredictResponse(BaseModel):
    results: list[PredictResponse]
    total_latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    total_predictions: int
    uptime_seconds: float


class MetricsSummary(BaseModel):
    total_predictions: int
    positive_ratio: float
    negative_ratio: float
    avg_confidence: float
    avg_latency_ms: float
    predictions_last_hour: int
    predictions_last_24h: int
