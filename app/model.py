"""
Model loading and inference.
Uses DistilBERT fine-tuned on SST-2 (binary sentiment: POSITIVE / NEGATIVE).
Model is loaded once at startup and reused across requests.
"""

import time
import logging
from functools import lru_cache
from transformers import pipeline, Pipeline

logger = logging.getLogger(__name__)

MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
MODEL_VERSION = "distilbert-sst2-v1"


@lru_cache(maxsize=1)
def load_model() -> Pipeline:
    """Load and cache the HuggingFace pipeline. Called once at startup."""
    logger.info(f"Loading model: {MODEL_NAME}")
    start = time.time()
    clf = pipeline(
        task="text-classification",
        model=MODEL_NAME,
        device=-1,          # CPU; change to 0 for GPU
        truncation=True,
        max_length=512,
    )
    elapsed = (time.time() - start) * 1000
    logger.info(f"Model loaded in {elapsed:.1f}ms")
    return clf


def predict_one(text: str) -> dict:
    """
    Run inference on a single text.

    Returns:
        {
            "label": "POSITIVE" | "NEGATIVE",
            "score": float,          # model confidence [0, 1]
            "latency_ms": float
        }
    """
    clf = load_model()
    start = time.perf_counter()
    result = clf(text)[0]
    latency_ms = (time.perf_counter() - start) * 1000

    return {
        "label": result["label"],
        "score": round(result["score"], 6),
        "latency_ms": round(latency_ms, 2),
    }


def predict_batch(texts: list[str]) -> list[dict]:
    """
    Run inference on a list of texts in one forward pass (batched).
    More efficient than calling predict_one in a loop.
    """
    clf = load_model()
    start = time.perf_counter()
    results = clf(texts, batch_size=8)
    total_ms = (time.perf_counter() - start) * 1000
    per_ms = total_ms / len(texts)

    return [
        {
            "label": r["label"],
            "score": round(r["score"], 6),
            "latency_ms": round(per_ms, 2),
        }
        for r in results
    ]
