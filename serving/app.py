"""
FastAPI serving container for OutfitTransformer on Vertex AI.

Endpoints:
    POST /predict  — Single-pass embedding prediction for unfilled outfit slots
    POST /generate — Full iterative outfit generation (testing)
    GET  /health   — Health check for Vertex AI
"""

import asyncio
import json
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, Request, Response  # type: ignore
from pydantic import BaseModel, Field, field_validator
from transformers import PreTrainedModel

# ---------------------------------------------------------------------------
# Structured JSON logging for Cloud Logging
# ---------------------------------------------------------------------------


class _JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "severity": record.levelname,
            "message": record.getMessage(),
            "module": record.module,
        }
        if record.exc_info and record.exc_info[0] is not None:
            log_entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_entry)


handler = logging.StreamHandler()
handler.setFormatter(_JSONFormatter())
logging.root.handlers = [handler]
logging.root.setLevel(logging.INFO)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

NUM_SLOTS = 6
EMBED_DIM = 768

# ---------------------------------------------------------------------------
# Module-level model state
# ---------------------------------------------------------------------------

model: PreTrainedModel | None = None
device: torch.device | None = None

# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


def _download_gcs_artifacts(gcs_uri: str, dest: str) -> None:
    """Download model artifacts from GCS to a local directory."""
    from google.cloud import storage

    # Parse gs://bucket/prefix
    parts = gcs_uri.replace("gs://", "").split("/", 1)
    bucket_name = parts[0]
    prefix = parts[1] if len(parts) > 1 else ""

    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blobs = list(bucket.list_blobs(prefix=prefix))

    dest_path = Path(dest)
    dest_path.mkdir(parents=True, exist_ok=True)

    for blob in blobs:
        if blob.name.endswith("/"):
            continue
        # Preserve relative path under prefix
        rel = blob.name[len(prefix) :].lstrip("/")
        local_file = dest_path / rel
        local_file.parent.mkdir(parents=True, exist_ok=True)
        blob.download_to_filename(str(local_file))
        logger.info(f"Downloaded {blob.name} -> {local_file}")


def _load_model() -> None:
    """Load the OutfitTransformer model at startup."""
    global model, device
    from transformers import AutoModel

    device = torch.device("cpu")
    gcs_uri = os.environ.get("AIP_STORAGE_URI")

    if gcs_uri:
        # Vertex AI: download artifacts from GCS
        model_dir = "/tmp/model"
        logger.info(f"Downloading model artifacts from {gcs_uri}")
        _download_gcs_artifacts(gcs_uri, model_dir)
        # Add model dir to path so outfit_transformer.py is importable
        sys.path.insert(0, model_dir)
        model = AutoModel.from_pretrained(model_dir, trust_remote_code=True)
    else:
        # Local dev: load from HuggingFace
        logger.info("AIP_STORAGE_URI not set, loading from HuggingFace")
        model = AutoModel.from_pretrained(
            "mohowu/outfit-recommendation", trust_remote_code=True
        )

    model.to(device).eval()  # type: ignore
    logger.info("Model loaded successfully")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_model()
    yield


app = FastAPI(title="OutfitTransformer Serving", lifespan=lifespan)

# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

_health_route = os.environ.get("AIP_HEALTH_ROUTE", "/health")


@app.api_route(_health_route, methods=["GET"])
async def health():
    if model is None:
        return Response(status_code=503, content="Model not loaded")
    return {"status": "healthy"}


# ---------------------------------------------------------------------------
# /predict — single-pass embedding prediction
# ---------------------------------------------------------------------------


class PredictInstance(BaseModel):
    slots: dict[str, list[float]] = Field(
        ..., description="Seed embeddings keyed by slot index (string)"
    )
    empty_slots: list[int] = Field(
        default_factory=list,
        description="Slot indices intentionally left empty",
    )

    @field_validator("slots")
    @classmethod
    def validate_slots(cls, v: dict[str, list[float]]) -> dict[str, list[float]]:
        for key, emb in v.items():
            idx = int(key)
            if idx < 0 or idx >= NUM_SLOTS:
                raise ValueError(f"Slot index {key} out of range [0, {NUM_SLOTS})")
            if len(emb) != EMBED_DIM:
                raise ValueError(
                    f"Embedding for slot {key} has {len(emb)} dims, expected {EMBED_DIM}"
                )
        return v

    @field_validator("empty_slots")
    @classmethod
    def validate_empty_slots(cls, v: list[int]) -> list[int]:
        for idx in v:
            if idx < 0 or idx >= NUM_SLOTS:
                raise ValueError(
                    f"Empty slot index {idx} out of range [0, {NUM_SLOTS})"
                )
        return v


class PredictRequest(BaseModel):
    instances: list[PredictInstance]


class PredictResponse(BaseModel):
    predictions: list[dict]


def _run_predict(instances: list[PredictInstance]) -> list[dict]:
    """Run single-pass prediction (called in thread)."""
    batch_size = len(instances)
    x = torch.zeros(batch_size, NUM_SLOTS, EMBED_DIM, device=device)
    empty_mask = torch.zeros(batch_size, NUM_SLOTS, dtype=torch.bool, device=device)
    loss_mask = torch.zeros(batch_size, NUM_SLOTS, dtype=torch.bool, device=device)

    for i, inst in enumerate(instances):
        seed_slots = set()
        for key, emb in inst.slots.items():
            slot_idx = int(key)
            x[i, slot_idx] = torch.tensor(emb, dtype=torch.float32, device=device)
            seed_slots.add(slot_idx)

        empty_set = set(inst.empty_slots)
        for slot_idx in empty_set:
            empty_mask[i, slot_idx] = True

        # Predict slots that are neither seeded nor empty
        for slot_idx in range(NUM_SLOTS):
            if slot_idx not in seed_slots and slot_idx not in empty_set:
                loss_mask[i, slot_idx] = True

    with torch.no_grad():
        predictions = model(x, empty_mask, loss_mask)  # type: ignore

    results = []
    for i in range(batch_size):
        embeddings = {}
        for slot_idx in range(NUM_SLOTS):
            if loss_mask[i, slot_idx]:
                embeddings[str(slot_idx)] = predictions[i, slot_idx].tolist()
        results.append({"embeddings": embeddings})

    return results


_predict_route = os.environ.get("AIP_PREDICT_ROUTE", "/predict")


@app.post(_predict_route)
async def predict(request: PredictRequest):
    start = time.monotonic()
    results = await asyncio.to_thread(_run_predict, request.instances)
    latency_ms = (time.monotonic() - start) * 1000

    num_predicted = sum(len(r["embeddings"]) for r in results)
    logger.info(
        json.dumps(
            {
                "endpoint": "predict",
                "latency_ms": round(latency_ms, 1),
                "batch_size": len(request.instances),
                "num_slots_predicted": num_predicted,
            }
        )
    )
    return PredictResponse(predictions=results)


# ---------------------------------------------------------------------------
# /generate — full iterative outfit generation
# ---------------------------------------------------------------------------


class GenerateInstance(BaseModel):
    seed_item_ids: list[str]
    fill_slots: list[str] = Field(default_factory=list)
    inventory: dict[str, dict] = Field(
        ..., description='Item ID -> {"embedding": [...], "category": "..."}'
    )

    @field_validator("inventory")
    @classmethod
    def validate_inventory(cls, v: dict[str, dict]) -> dict[str, dict]:
        for item_id, item_data in v.items():
            if "embedding" not in item_data:
                raise ValueError(f"Item '{item_id}' missing 'embedding' field")
            if "category" not in item_data:
                raise ValueError(f"Item '{item_id}' missing 'category' field")
            if len(item_data["embedding"]) != EMBED_DIM:
                raise ValueError(
                    f"Item '{item_id}' embedding has {len(item_data['embedding'])} dims, "
                    f"expected {EMBED_DIM}"
                )
        return v


class GenerateRequest(BaseModel):
    instances: list[GenerateInstance]


@app.post("/generate")
async def generate(request: GenerateRequest):
    start = time.monotonic()

    results = []
    for inst in request.instances:
        result = await asyncio.to_thread(_run_generate, inst)
        results.append(result)

    latency_ms = (time.monotonic() - start) * 1000
    logger.info(
        json.dumps(
            {
                "endpoint": "generate",
                "latency_ms": round(latency_ms, 1),
                "batch_size": len(request.instances),
            }
        )
    )
    return {"predictions": results}


def _run_generate(inst: GenerateInstance) -> dict:
    """Run iterative outfit generation (called in thread)."""
    # Import InferenceEngine from wherever the model code lives
    from outfit_transformer import InferenceEngine  # type: ignore

    try:
        engine = InferenceEngine(
            model=model,
            inventory=inst.inventory,
            device=device,
        )
        outfit = engine.generate(
            seed_item_ids=inst.seed_item_ids,
            fill_slots=inst.fill_slots,
        )
    except KeyError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Convert int keys to string for JSON
    return {"outfit": {str(k): v for k, v in outfit.items()}}


# ---------------------------------------------------------------------------
# Generic error handler
# ---------------------------------------------------------------------------


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return Response(
        status_code=500,
        content=json.dumps({"detail": "Internal server error"}),
        media_type="application/json",
    )


# ---------------------------------------------------------------------------
# Local dev entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn  # type: ignore

    uvicorn.run(app, host="0.0.0.0", port=8080)
