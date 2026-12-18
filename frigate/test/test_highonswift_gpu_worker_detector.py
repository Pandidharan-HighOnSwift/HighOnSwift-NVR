"""The gpu_worker detector, against a mocked GPU worker."""

import os
import unittest
from email.parser import BytesParser
from email.policy import default
from pathlib import Path
from typing import Any
from unittest.mock import patch

import cv2
import httpx
import numpy as np
from ruamel.yaml import YAML

from frigate.config import FrigateConfig
from frigate.detectors.detector_config import ModelConfig, ModelTypeEnum
from frigate.detectors.detector_types import api_types
from frigate.detectors.device import build_detector_config, parse_device, runner_names
from frigate.detectors.plugins.gpu_worker import (
    GpuWorkerDetector,
    GpuWorkerDetectorConfig,
)

EXAMPLE = Path(__file__).resolve().parents[2] / "config" / "remote-detect.example.yml"
URL = "http://pod.example:8000"
PERSON = [0, 0.9, 0.1, 0.2, 0.5, 0.6]
CAR = [2, 0.4, 0.0, 0.0, 1.0, 1.0]
# red, green, blue
COLOUR = (200, 100, 50)


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Worker:
    """A mocked GPU worker, recording the requests it gets."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.status = 200
        self.body: Any = {"detections": [PERSON, CAR], "count": 2}
        # raised, one per request, before any answer
        self.errors: list[type[httpx.TransportError]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.errors:
            raise self.errors.pop(0)("no answer", request=request)
        if self.status != 200:
            return httpx.Response(self.status, text="Bad Gateway")
        return httpx.Response(200, json=self.body)

    def form(self) -> dict[str, bytes]:
        """The multipart fields of the last request."""
        request = self.requests[-1]
        header = f"Content-Type: {request.headers['content-type']}\r\n\r\n"
        message = BytesParser(policy=default).parsebytes(
            header.encode() + request.read()
        )
        return {
            part.get_param("name", header="content-disposition"): part.get_payload(
                decode=True
            )
            for part in message.iter_parts()
        }


def frame(pixel: tuple[int, ...] = COLOUR, dtype: type = np.uint8) -> np.ndarray:
    return np.full((1, 640, 640, 3), pixel, dtype=dtype)


class GpuWorkerTest(unittest.TestCase):
    def setUp(self) -> None:
        # the developer's own .env must not reach these tests
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop("REMOTE_INFERENCE_URL", None)
        os.environ.pop("REMOTE_INFERENCE_API_KEY", None)
        self.worker = Worker()
        self.clock = Clock()

    def detector(
        self, model: dict[str, Any] | None = None, **options: Any
    ) -> GpuWorkerDetector:
        settings = {
            "width": 640,
            "height": 640,
            "model_type": "yolox",
            **(model or {}),
        }
        config = GpuWorkerDetectorConfig(
            type="gpu_worker",
            model=ModelConfig(**settings),
            **{"url": URL, **options},
        )
        return GpuWorkerDetector(
            config,
            transport=httpx.MockTransport(self.worker),
            clock=self.clock,
        )


class TestPlugin(unittest.TestCase):
    def test_it_is_registered(self) -> None:
        self.assertIs(api_types["gpu_worker"], GpuWorkerDetector)
        self.assertEqual(GpuWorkerDetector.supported_models, [ModelTypeEnum.yolox])

    def test_the_example_config_is_valid(self) -> None:
        config = FrigateConfig.parse_object(YAML(typ="safe").load(EXAMPLE.read_text()))

        model = config.primary_model
        self.assertEqual(model.model_type, ModelTypeEnum.yolox)
        self.assertEqual(model.merged_labelmap[0], "person")
        specs = [parse_device(raw) for raw in model.devices]
        # two concurrent detectors
        self.assertEqual(runner_names(specs), ["gpu_worker", "gpu_worker#2"])
        for spec in specs:
            detector = build_detector_config(spec, model)
            self.assertIsInstance(detector, GpuWorkerDetectorConfig)
            # secrets stay in the environment
            self.assertEqual((detector.url, detector.api_key), ("", ""))
        self.assertGreater(len(config.cameras), 1)
        for camera in config.cameras.values():
            self.assertEqual(camera.detect.tracker_type, "bytetrack")
            self.assertTrue(camera.motion.enabled)
            self.assertTrue(camera.snapshots.enabled)

    def test_a_device_can_name_the_worker(self) -> None:
        spec = parse_device("gpu_worker:https://abc-8000.proxy.runpod.net")

        detector = build_detector_config(spec, None)

        self.assertEqual(detector.url, "https://abc-8000.proxy.runpod.net")


class TestDetectRaw(GpuWorkerTest):
    def test_detections_fill_a_20_by_6_array(self) -> None:
        detections = self.detector().detect_raw(frame())

        self.assertEqual(detections.shape, (20, 6))
        self.assertEqual(detections.dtype, np.float32)
        np.testing.assert_allclose(detections[:2], [PERSON, CAR])
        self.assertFalse(detections[2:].any())

    def test_only_the_first_20_detections_are_kept(self) -> None:
        self.worker.body = {"detections": [PERSON] * 25}

        detections = self.detector().detect_raw(frame())

        self.assertEqual(detections.shape, (20, 6))
        np.testing.assert_allclose(detections[19], PERSON)

    def test_an_empty_answer_is_an_empty_array(self) -> None:
        self.worker.body = {"detections": []}

        self.assertFalse(self.detector().detect_raw(frame()).any())

    def test_the_request(self) -> None:
        self.detector(api_key="secret", score_threshold=0.35).detect_raw(frame())

        request = self.worker.requests[0]
        self.assertEqual(request.method, "POST")
        self.assertEqual(str(request.url), f"{URL}/infer/detect")
        self.assertEqual(request.headers["X-API-Key"], "secret")
        self.assertEqual(self.worker.form()["score_threshold"], b"0.35")
        self.assertTrue(self.worker.form()["file"].startswith(b"\xff\xd8"))

    def test_the_url_and_key_can_come_from_the_environment(self) -> None:
        os.environ["REMOTE_INFERENCE_URL"] = "http://from-env:8000/"
        os.environ["REMOTE_INFERENCE_API_KEY"] = "env-secret"

        self.detector(url="").detect_raw(frame())

        request = self.worker.requests[0]
        self.assertEqual(str(request.url), "http://from-env:8000/infer/detect")
        self.assertEqual(request.headers["X-API-Key"], "env-secret")

    def test_no_key_sends_no_header(self) -> None:
        self.detector().detect_raw(frame())

        self.assertNotIn("X-API-Key", self.worker.requests[0].headers)

    def test_no_url_detects_nothing(self) -> None:
        with self.assertLogs("frigate.detectors.plugins.gpu_worker", "ERROR"):
            detector = self.detector(url="")

        self.assertFalse(detector.detect_raw(frame()).any())
        self.assertEqual(self.worker.requests, [])

    def test_the_jpeg_is_bgr_whatever_the_tensor(self) -> None:
        rgb = frame()
        bgr = frame(COLOUR[::-1])
        cases = {
            "rgb int nhwc": ({}, rgb),
            "bgr int nhwc": ({"input_pixel_format": "bgr"}, bgr),
            "rgb int nchw": ({"input_tensor": "nchw"}, rgb.transpose(0, 3, 1, 2)),
            "rgb float nchw": (
                {"input_tensor": "nchw", "input_dtype": "float"},
                rgb.transpose(0, 3, 1, 2).astype(np.float32) / 255,
            ),
            "rgb float_denorm": (
                {"input_dtype": "float_denorm"},
                rgb.astype(np.float32),
            ),
        }
        for name, (model, tensor) in cases.items():
            with self.subTest(name):
                self.detector(model).detect_raw(tensor)

                sent = np.frombuffer(self.worker.form()["file"], np.uint8)
                image = cv2.imdecode(sent, cv2.IMREAD_COLOR)
                self.assertEqual(image.shape, (640, 640, 3))
                np.testing.assert_allclose(image[320, 320], COLOUR[::-1], atol=3)

    def test_yuv_input_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            self.detector({"input_pixel_format": "yuv"})


class TestCircuitBreaker(GpuWorkerTest):
    def assert_opens_then_recovers(self, fail: Any, heal: Any) -> None:
        detector = self.detector(retry_after_sec=30)
        fail()

        with self.assertLogs("frigate.detectors.plugins.gpu_worker", "WARNING"):
            first = detector.detect_raw(frame())
        self.assertEqual(first.shape, (20, 6))
        self.assertEqual(first.dtype, np.float32)
        self.assertFalse(first.any())

        heal()
        self.clock.now += 29.9
        for _ in range(3):
            self.assertFalse(detector.detect_raw(frame()).any())
        self.assertEqual(len(self.worker.requests), 1)  # not asked while open

        self.clock.now += 0.1
        with self.assertLogs("frigate.detectors.plugins.gpu_worker", "INFO"):
            recovered = detector.detect_raw(frame())
        np.testing.assert_allclose(recovered[0], PERSON)
        self.assertEqual(len(self.worker.requests), 2)

    def test_error_statuses(self) -> None:
        # a stopped Pod has answered with 404 as well as 502 and 503
        for status in (500, 502, 503, 404, 401):
            with self.subTest(status):
                self.worker = Worker()
                self.assert_opens_then_recovers(
                    lambda: setattr(self.worker, "status", status),
                    lambda: setattr(self.worker, "status", 200),
                )

    def test_transport_errors(self) -> None:
        for error in (httpx.ConnectTimeout, httpx.ReadTimeout, httpx.ConnectError):
            with self.subTest(error.__name__):
                self.worker = Worker()
                self.assert_opens_then_recovers(
                    lambda: self.worker.errors.append(error), lambda: None
                )

    def test_answers_that_are_not_detections(self) -> None:
        good = {"detections": [PERSON]}
        for body in ({}, [], {"detections": [[1, 2, 3]]}, {"detections": "none"}):
            with self.subTest(body=body):
                self.worker = Worker()
                self.assert_opens_then_recovers(
                    lambda: setattr(self.worker, "body", body),
                    lambda: setattr(self.worker, "body", good),
                )

    def test_a_dropped_keep_alive_connection_is_retried(self) -> None:
        self.worker.errors = [httpx.RemoteProtocolError]

        detections = self.detector().detect_raw(frame())

        np.testing.assert_allclose(detections[0], PERSON)
        self.assertEqual(len(self.worker.requests), 2)


if __name__ == "__main__":
    unittest.main()
