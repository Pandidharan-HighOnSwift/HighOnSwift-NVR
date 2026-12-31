"""Lazy SigLIP 2 image and text embedder for semantic search.

Only Google's SigLIP checkpoints (Apache-2.0) are loaded. torch and transformers
are imported on the first call, so they do not slow the worker's startup.
"""

import importlib.util
import io
import logging
import os
import threading
from typing import Any

import numpy as np
from PIL import Image

logger = logging.getLogger("gpu-worker.semantic")

DEFAULT_MODEL_ID = "google/siglip2-base-patch16-224"
FALLBACK_MODEL_ID = "google/siglip-base-patch16-224"
# the text length both checkpoints were trained with
MAX_TEXT_TOKENS = 64


class EmbedderUnavailable(RuntimeError):
    """The model cannot be loaded."""


def installed(package: str) -> bool:
    try:
        return importlib.util.find_spec(package) is not None
    except ValueError:
        # already imported, without a spec
        return True


def decode_image(data: bytes) -> Image.Image:
    """A JPEG or PNG as an RGB image."""
    try:
        with Image.open(io.BytesIO(data), formats=["JPEG", "PNG"]) as opened:
            return opened.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise ValueError("file is not a readable JPEG or PNG") from error


def normalize(features: Any) -> list[float]:
    """The first row of a model output as an L2-normalized float32 vector."""
    # transformers 5 wraps the features in an output object, 4 returns them bare
    features = getattr(features, "pooler_output", features)
    vector = np.asarray(features[0].detach().cpu().numpy(), dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm == 0.0:
        raise RuntimeError("the model returned a vector that cannot be normalized")
    return (vector / norm).tolist()


class SemanticEmbedder:
    """Embeds images and text queries into one vector space."""

    def __init__(self, model_id: str | None = None) -> None:
        self.model_id = (
            model_id or os.environ.get("SEMANTIC_MODEL_ID") or DEFAULT_MODEL_ID
        )
        self.device: str | None = None
        self.error: str | None = None
        self._model: Any = None
        self._processor: Any = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def status(self) -> dict[str, Any]:
        """Readiness for /health. It never loads the model."""
        return {
            "loaded": self.loaded,
            "available": installed("torch") and installed("transformers"),
            "model": self.model_id,
            "device": self.device,
            "error": self.error,
        }

    def embed_image(self, image_bytes: bytes) -> list[float]:
        image = decode_image(image_bytes)
        self._load()
        inputs = self._processor(images=image, return_tensors="pt")
        return self._embed("get_image_features", inputs)

    def embed_text(self, query: str) -> list[float]:
        query = query.strip()
        if not query:
            raise ValueError("query is empty")
        self._load()
        # a fast tokenizer must not change its padding from two threads at once
        with self._lock:
            inputs = self._processor(
                # the models were trained on lower case text
                text=[query.lower()],
                padding="max_length",
                truncation=True,
                max_length=MAX_TEXT_TOKENS,
                return_tensors="pt",
            )
        return self._embed("get_text_features", inputs)

    def _embed(self, method: str, inputs: Any) -> list[float]:
        import torch

        with torch.inference_mode():
            features = getattr(self._model, method)(**inputs.to(self.device))
        return normalize(features)

    def _load(self) -> None:
        if self.loaded:
            return
        with self._lock:
            if self.loaded:
                return
            try:
                self._load_model()
            except Exception as error:
                # not remembered as a failure: the next call tries again
                logger.exception("cannot load %s", self.model_id)
                self.error = str(error)
                raise EmbedderUnavailable(
                    "the semantic embedding model is not available"
                ) from error
            self.error = None

    def _load_model(self) -> None:
        if not (
            self.model_id.startswith("google/siglip") or os.path.isdir(self.model_id)
        ):
            raise ValueError(f"{self.model_id} is not a Google SigLIP model")

        import torch
        import transformers

        # only a missing library feature switches models: vectors of two models
        # cannot be compared, so a failed download must not change the model
        if "siglip2" in self.model_id and not hasattr(transformers, "Siglip2Model"):
            logger.warning(
                "transformers has no SigLIP 2 support, using %s", FALLBACK_MODEL_ID
            )
            self.model_id = FALLBACK_MODEL_ID

        device = "cuda" if torch.cuda.is_available() else "cpu"
        processor = transformers.AutoProcessor.from_pretrained(self.model_id)
        model = transformers.AutoModel.from_pretrained(self.model_id)
        model = model.float().to(device).eval()
        self._processor = processor
        self.device = device
        self._model = model
        logger.info("%s is running on %s", self.model_id, device)
