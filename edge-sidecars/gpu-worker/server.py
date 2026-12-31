"""FastAPI app of the GPU inference worker.

Run with: uvicorn server:create_app --factory --host 0.0.0.0 --port 8000
"""

import hmac
import io
import logging
import os
import time
from collections.abc import Awaitable, Callable
from typing import Annotated, Any

import numpy as np
import onnxruntime
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from models import (
    CUDA,
    DEFAULT_DETECT_SCORE_THRESHOLD,
    ModelRegistry,
    load_models,
)
from PIL import Image
from pydantic import BaseModel
from semantic_embedder import EmbedderUnavailable, SemanticEmbedder

logger = logging.getLogger("gpu-worker.server")

MAX_IMAGE_BYTES = 5_000_000
# left open for RunPod's readiness probe
OPEN_PATHS = frozenset({"/health"})


class TextQuery(BaseModel):
    query: str


def read_upload(upload: UploadFile) -> bytes:
    data = upload.file.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "image is larger than 5 MB")
    return data


def decode_jpeg(upload: UploadFile) -> np.ndarray:
    """The uploaded JPEG as a BGR image."""
    data = read_upload(upload)
    try:
        with Image.open(io.BytesIO(data), formats=["JPEG"]) as opened:
            rgb = np.asarray(opened.convert("RGB"))
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise HTTPException(400, "file is not a readable JPEG") from error
    return np.ascontiguousarray(rgb[:, :, ::-1])


def require_loaded(loaded: bool, name: str) -> None:
    if not loaded:
        raise HTTPException(503, f"the {name} model is not loaded")


def elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 2)


def embedding_response(
    embedder: SemanticEmbedder, embed: Callable[[], list[float]]
) -> dict[str, Any]:
    try:
        embedding = embed()
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    except EmbedderUnavailable as error:
        raise HTTPException(503, str(error)) from error
    # read after embedding, which may have switched to the fallback model
    return {"embedding": embedding, "dim": len(embedding), "model": embedder.model_id}


def create_app(
    models: ModelRegistry | None = None,
    api_key: str | None = None,
    embedder: SemanticEmbedder | None = None,
) -> FastAPI:
    """Build the app, loading the models and INFERENCE_API_KEY unless given."""
    key = os.environ.get("INFERENCE_API_KEY", "") if api_key is None else api_key
    if not key:
        logger.warning("INFERENCE_API_KEY is not set: the API accepts any caller")
    registry = models or load_models()
    semantic = embedder or SemanticEmbedder()
    app = FastAPI(title="HighOnSwift GPU worker")

    @app.middleware("http")
    async def require_api_key(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if key and request.url.path not in OPEN_PATHS:
            # header values arrive as latin-1, so this recovers the bytes sent
            given = request.headers.get("x-api-key", "").encode("latin-1")
            if not hmac.compare_digest(given, key.encode()):
                return JSONResponse({"detail": "invalid API key"}, status_code=401)
        return await call_next(request)

    @app.get("/health")
    def health() -> dict[str, Any]:
        providers = onnxruntime.get_available_providers()
        return {
            "status": "ok",
            "gpu_available": CUDA in providers,
            "providers": providers,
            "models": registry.status(),
            "semantic": semantic.status(),
        }

    # plain functions, so inference runs in the thread pool
    @app.post("/infer/detect")
    def infer_detect(
        file: Annotated[UploadFile, File()],
        score_threshold: Annotated[
            float, Form(ge=0.0, le=1.0)
        ] = DEFAULT_DETECT_SCORE_THRESHOLD,
    ) -> dict[str, Any]:
        require_loaded(registry.detect.loaded, "object detection")
        image = decode_jpeg(file)
        started = time.perf_counter()
        detections = registry.detect.detect(image, score_threshold)
        return {
            "detections": detections,
            "count": len(detections),
            "latency_ms": elapsed_ms(started),
        }

    @app.post("/infer/reid")
    def infer_reid(file: Annotated[UploadFile, File()]) -> dict[str, Any]:
        require_loaded(registry.reid.loaded, "Re-ID")
        image = decode_jpeg(file)
        started = time.perf_counter()
        embedding = registry.reid.embed(image)
        return {
            "embedding": embedding,
            "dim": len(embedding),
            "model": registry.reid.name,
            "latency_ms": elapsed_ms(started),
        }

    @app.post("/infer/face")
    def infer_face(
        file: Annotated[UploadFile, File()],
        person_height_px: Annotated[int | None, Form(ge=0)] = None,
    ) -> dict[str, Any]:
        require_loaded(registry.face.loaded, "face detection")
        image = decode_jpeg(file)
        started = time.perf_counter()
        result = registry.face.analyze(image, person_height_px)
        return {
            "face_hidden": result.face_hidden,
            "face_detected": result.face_detected,
            "face_score": result.face_score,
            "face_embedding": result.face_embedding,
            "latency_ms": elapsed_ms(started),
        }

    @app.post("/infer/anpr")
    def infer_anpr(file: Annotated[UploadFile, File()]) -> dict[str, Any]:
        require_loaded(registry.anpr.loaded, "ANPR")
        image = decode_jpeg(file)
        started = time.perf_counter()
        result = registry.anpr.recognize(image)
        return {
            "plate": result.plate,
            "raw_text": result.raw_text,
            "confidence": result.confidence,
            "latency_ms": elapsed_ms(started),
        }

    @app.post("/infer/embed-image")
    def infer_embed_image(file: Annotated[UploadFile, File()]) -> dict[str, Any]:
        data = read_upload(file)
        return embedding_response(semantic, lambda: semantic.embed_image(data))

    @app.post("/infer/embed-text")
    def infer_embed_text(body: TextQuery) -> dict[str, Any]:
        return embedding_response(semantic, lambda: semantic.embed_text(body.query))

    return app
