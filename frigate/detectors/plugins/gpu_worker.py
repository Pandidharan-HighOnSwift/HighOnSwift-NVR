"""Object detection on the HighOnSwift GPU worker, over HTTP.

Each frame goes to POST <url>/infer/detect as a JPEG. A worker that cannot
answer never raises into Frigate: the frame has no detections, and the worker is
left alone for retry_after_sec so that the watchdog is not kept waiting.
"""

import logging
import os
import time
from collections.abc import Callable
from typing import ClassVar, Literal

import cv2
import httpx
import numpy as np
from pydantic import ConfigDict, Field

from frigate.detectors.detection_api import DetectionApi
from frigate.detectors.detector_config import (
    BaseDetectorConfig,
    InputDTypeEnum,
    ModelTypeEnum,
    PixelFormatEnum,
)

logger = logging.getLogger(__name__)

DETECTOR_KEY = "gpu_worker"
MAX_DETECTIONS = 20


class GpuWorkerDetectorConfig(BaseDetectorConfig):
    """Detect objects on a HighOnSwift GPU worker, such as one on RunPod."""

    model_config = ConfigDict(
        title="GPU worker",
    )
    # so that "gpu_worker:<url>" in a model's devices names the worker
    device_spec_field: ClassVar[str] = "url"

    type: Literal[DETECTOR_KEY]
    url: str = Field(
        default="",
        title="Worker URL",
        description="Address of the GPU worker. Blank uses REMOTE_INFERENCE_URL.",
    )
    api_key: str = Field(
        default="",
        title="API key",
        description="Sent as X-API-Key. Blank uses REMOTE_INFERENCE_API_KEY.",
    )
    timeout_sec: float = Field(
        default=2.5,
        gt=0,
        title="Request timeout",
        description="Seconds to wait for the worker to connect or to answer.",
    )
    jpeg_quality: int = Field(
        default=85,
        ge=1,
        le=100,
        title="JPEG quality",
        description="Quality of the frames sent to the worker.",
    )
    retry_after_sec: float = Field(
        default=30.0,
        ge=0,
        title="Retry delay",
        description="Seconds a worker that failed is left alone.",
    )
    score_threshold: float = Field(
        default=0.2,
        ge=0,
        le=1,
        title="Score threshold",
        description="The worker drops detections scoring at or below this.",
    )


class GpuWorkerDetector(DetectionApi):
    type_key = DETECTOR_KEY
    supported_models = [ModelTypeEnum.yolox]

    def __init__(
        self,
        detector_config: GpuWorkerDetectorConfig,
        *,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        super().__init__(detector_config)

        self.pixel_format = detector_config.model.input_pixel_format
        self.input_dtype = detector_config.model.input_dtype
        if self.pixel_format == PixelFormatEnum.yuv:
            raise ValueError("gpu_worker needs input_pixel_format bgr or rgb")

        url = detector_config.url or os.environ.get("REMOTE_INFERENCE_URL", "")
        self.url = url.strip().rstrip("/")
        key = detector_config.api_key or os.environ.get("REMOTE_INFERENCE_API_KEY", "")
        self.jpeg_quality = detector_config.jpeg_quality
        self.retry_after_sec = detector_config.retry_after_sec
        self.score_threshold = detector_config.score_threshold
        self.client = httpx.Client(
            headers={"X-API-Key": key} if key else {},
            timeout=detector_config.timeout_sec,
            transport=transport,
        )
        self._clock = clock
        self._retry_at = 0.0
        self._failing = False

        if not self.url:
            logger.error(
                "GPU worker: no url is set, nor REMOTE_INFERENCE_URL, "
                "so nothing will be detected"
            )

    def detect_raw(self, tensor_input: np.ndarray) -> np.ndarray:
        detections = np.zeros((MAX_DETECTIONS, 6), np.float32)
        if not self.url or self._clock() < self._retry_at:
            return detections

        jpeg = self._encode(tensor_input)
        try:
            rows = self._request(jpeg)
        except (
            httpx.HTTPError,
            httpx.InvalidURL,
            # an answer that is not what the worker sends
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            self._retry_at = self._clock() + self.retry_after_sec
            self._failing = True
            logger.warning(
                "GPU worker failed, no detections for %.0f s: %s: %s",
                self.retry_after_sec,
                type(error).__name__,
                error,
            )
            return detections

        if self._failing:
            self._failing = False
            logger.info("GPU worker is answering again")
        detections[: len(rows)] = rows
        return detections

    def _encode(self, tensor_input: np.ndarray) -> bytes:
        """The one frame of the model input tensor as a JPEG."""
        image = tensor_input[0]
        if image.shape[-1] != 3:
            image = image.transpose(1, 2, 0)
        if self.input_dtype == InputDTypeEnum.float:  # 0 to 1
            image = image * 255
        if image.dtype != np.uint8:
            image = np.clip(np.rint(image), 0, 255).astype(np.uint8)
        # OpenCV, and so the worker, takes BGR
        if self.pixel_format == PixelFormatEnum.rgb:
            image = image[:, :, ::-1]

        encoded, jpeg = cv2.imencode(
            ".jpg",
            np.ascontiguousarray(image),
            [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality],
        )
        if not encoded:
            raise RuntimeError("could not encode the frame as a JPEG")
        return jpeg.tobytes()

    def _request(self, jpeg: bytes) -> np.ndarray:
        """The worker's detections as rows of 6, at most 20."""

        def post() -> httpx.Response:
            return self.client.post(
                f"{self.url}/infer/detect",
                files={"file": ("frame.jpg", jpeg, "image/jpeg")},
                data={"score_threshold": str(self.score_threshold)},
            )

        try:
            response = post()
        except httpx.RemoteProtocolError:
            # a kept-alive connection the server has since closed: use a new one
            response = post()
        response.raise_for_status()

        rows = np.asarray(response.json()["detections"], np.float32)
        if rows.size == 0:
            return rows.reshape(0, 6)
        if rows.ndim != 2 or rows.shape[1] != 6:
            raise ValueError(f"unexpected detections of shape {rows.shape}")
        return rows[:MAX_DETECTIONS]
