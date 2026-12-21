#!/usr/bin/env python3
"""Benchmark every active HighOnSwift-NVR model, and two end-to-end pipelines.

Local mode times the real gpu-worker code (edge-sidecars/gpu-worker/models.py)
and the real edge code (analytics-engine reid.py, face_hidden.py, anpr.py) on
this machine. With --remote-url the same frames are sent to a running
gpu-worker over HTTP (for example a RunPod L4), so the two reports compare.

Every timed call is one frame or crop at a time (batch 1): --warmup untimed
passes, then --iterations passes timed with time.perf_counter(). The device of
each model is read from its live session, never from what was asked for.

    python scripts/benchmark_models.py --report project-docs/Performance_Benchmark_Laptop.md
    python scripts/benchmark_models.py --remote-url https://<pod>-8000.proxy.runpod.net \
        --api-key $INFERENCE_API_KEY --report project-docs/Performance_Benchmark_RunPod.md
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
GPU_WORKER_DIR = REPO / "edge-sidecars" / "gpu-worker"
ANALYTICS_DIR = REPO / "edge-sidecars" / "analytics-engine"
TRACK_DIR = REPO / "frigate" / "track"

PERSON_CLASS = 0
VEHICLE_CLASSES = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
COCO_NAMES = {0: "person", **VEHICLE_CLASSES}
ACTIVE_REID = "osnet_ain_x1_0.onnx"  # docker-compose.override.yml default
PLATE_OCR_FILE = "cct_xs_v2_global.onnx"
CAMERAS = ("cam1", "cam2", "cam3")


# --------------------------------------------------------------------------
# timing
# --------------------------------------------------------------------------


def summarize(samples_ms: list[float]) -> dict[str, float]:
    mean = statistics.fmean(samples_ms)
    return {
        "mean_ms": mean,
        "p50_ms": float(np.percentile(samples_ms, 50)),
        "p95_ms": float(np.percentile(samples_ms, 95)),
        "fps": 1000.0 / mean if mean > 0 else float("inf"),
        "n": len(samples_ms),
    }


def measure(fn: Any, pool: list[Any], warmup: int, iterations: int) -> dict[str, float]:
    """Time fn(item) one item at a time, cycling through pool."""
    for i in range(warmup):
        fn(pool[i % len(pool)])
    samples = []
    for i in range(iterations):
        item = pool[(warmup + i) % len(pool)]
        started = time.perf_counter()
        fn(item)
        samples.append((time.perf_counter() - started) * 1000.0)
    return summarize(samples)


def size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024) if path.is_file() else 0.0


# --------------------------------------------------------------------------
# environment
# --------------------------------------------------------------------------


def run_text(command: list[str]) -> str:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def cpu_model() -> str:
    if os.environ.get("BENCH_HOST_CPU"):
        return os.environ["BENCH_HOST_CPU"]
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def ram_gb() -> str:
    if os.environ.get("BENCH_HOST_RAM"):
        return os.environ["BENCH_HOST_RAM"]
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemTotal"):
                return f"{int(line.split()[1]) / 1024 / 1024:.1f} GB"
    return "unknown"


def git_info() -> tuple[str, str]:
    branch = os.environ.get("BENCH_GIT_BRANCH", "")
    commit = os.environ.get("BENCH_GIT_COMMIT", "")
    base = ["git", "-c", "safe.directory=*", "-C", str(REPO)]
    branch = branch or run_text([*base, "rev-parse", "--abbrev-ref", "HEAD"])
    commit = commit or run_text([*base, "rev-parse", "--short", "HEAD"])
    return branch or "unknown", commit or "unknown"


def gpu_info() -> dict[str, str]:
    query = "name,memory.total,driver_version,memory.used"
    out = run_text(
        ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"]
    )
    if not out:
        return {"name": "none detected", "vram_mb": "", "driver": "", "used_mb": ""}
    name, total, driver, used = [part.strip() for part in out.splitlines()[0].split(",")]
    return {"name": name, "vram_mb": total, "driver": driver, "used_mb": used}


def gpu_used_mb() -> str:
    return gpu_info()["used_mb"]


def environment() -> dict[str, Any]:
    import onnxruntime

    branch, commit = git_info()
    gpu = gpu_info()
    in_container = Path("/.dockerenv").exists()
    host_os = os.environ.get("BENCH_HOST_OS") or f"{platform.system()} {platform.release()}"
    return {
        "os": host_os + (" (benchmarked in a Linux container)" if in_container else ""),
        "cpu": cpu_model(),
        "cores": os.cpu_count(),
        "ram": ram_gb(),
        "gpu": gpu,
        "python": platform.python_version(),
        "onnxruntime": onnxruntime.__version__,
        "providers": onnxruntime.get_available_providers(),
        "opencv": cv2.__version__,
        "opencv_cuda_devices": int(cv2.cuda.getCudaEnabledDeviceCount())
        if hasattr(cv2, "cuda")
        else 0,
        "numpy": np.__version__,
        "branch": branch,
        "commit": commit,
        "started_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


# --------------------------------------------------------------------------
# test media
# --------------------------------------------------------------------------


def find_video(kind: str, roots: list[Path]) -> Path | None:
    words = ("person",) if kind == "person" else ("vehicle", "anpr", "plate")
    for root in roots:
        if not root.is_dir():
            continue
        videos = sorted(root.glob("*.mp4"))
        for video in videos:
            if any(word in video.name.lower() for word in words):
                return video
    for root in roots:
        videos = sorted(root.glob("*.mp4")) if root.is_dir() else []
        if videos:
            return videos[0]
    return None


def read_frames(video: Path, count: int, stride: int) -> list[np.ndarray]:
    """count frames, stride apart, from the start of the video, in order."""
    capture = cv2.VideoCapture(str(video))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    frames: list[np.ndarray] = []
    index = 0
    while len(frames) < count:
        if total and index >= total:
            break
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
        index += stride
    capture.release()
    return frames


def synthetic_frames(count: int, width: int = 1280, height: int = 720) -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    return [
        cv2.GaussianBlur(rng.integers(0, 255, (height, width, 3), dtype=np.uint8), (0, 0), 3)
        for _ in range(count)
    ]


def load_media(args: argparse.Namespace) -> dict[str, Any]:
    roots = [REPO / "test-videos", REPO / "dummy-dvr-videos"]
    media: dict[str, Any] = {"synthetic": False}
    for kind in ("person", "vehicle"):
        video = find_video(kind, roots)
        frames = read_frames(video, args.pool_frames, args.frame_stride) if video else []
        if not frames:
            frames = synthetic_frames(args.pool_frames)
            media["synthetic"] = True
            media[f"{kind}_source"] = "synthetic BGR frames 1280x720"
        else:
            height, width = frames[0].shape[:2]
            media[f"{kind}_source"] = f"{video.name} ({width}x{height})"
        media[f"{kind}_frames"] = frames
    return media


def jpeg(image: np.ndarray, quality: int = 95) -> bytes:
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buffer.tobytes()


def box_px(detection: list[float], width: int, height: int) -> tuple[int, int, int, int]:
    """[class, score, ymin, xmin, ymax, xmax] as fractions to x1, y1, x2, y2 pixels."""
    _, _, ymin, xmin, ymax, xmax = detection
    return (int(xmin * width), int(ymin * height), int(xmax * width), int(ymax * height))


def crop(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray | None:
    x1, y1, x2, y2 = box
    x1, y1 = max(x1, 0), max(y1, 0)
    x2, y2 = min(x2, image.shape[1]), min(y2, image.shape[0])
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return image[y1:y2, x1:x2].copy()


# --------------------------------------------------------------------------
# ByteTrack (the real tracker files, with Frigate's config stubbed)
# --------------------------------------------------------------------------


def load_bytetracker() -> Any:
    """The real byte_tracker.py and centroid_tracker.py without the Frigate stack."""
    import types

    def package(name: str, path: Path | None = None) -> types.ModuleType:
        module = types.ModuleType(name)
        module.__path__ = [str(path)] if path else []  # type: ignore[attr-defined]
        sys.modules[name] = module
        return module

    def iou(first: Any, second: Any) -> float:
        x1, y1 = max(first[0], second[0]), max(first[1], second[1])
        x2, y2 = min(first[2], second[2]), min(first[3], second[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        union = (
            (first[2] - first[0]) * (first[3] - first[1])
            + (second[2] - second[0]) * (second[3] - second[1])
            - inter
        )
        return inter / union if union > 0 else 0.0

    package("frigate")
    config = package("frigate.config")
    config.DetectConfig = type("DetectConfig", (), {})  # type: ignore[attr-defined]
    track = package("frigate.track", TRACK_DIR)
    track.ObjectTracker = type("ObjectTracker", (), {})  # type: ignore[attr-defined]
    util = package("frigate.util")
    image = package("frigate.util.image")
    image.intersection_over_union = iou  # type: ignore[attr-defined]
    util.image = image  # type: ignore[attr-defined]
    import importlib

    return importlib.import_module("frigate.track.byte_tracker")


class Tracker:
    """ByteTracker fed with detections the way Frigate's object processing does."""

    def __init__(self, module: Any, width: int, height: int) -> None:
        self._module = module
        # Frigate's defaults at 5 fps: stationary threshold 10 s, no max_frames
        stationary = types_namespace(
            threshold=50, max_frames=types_namespace(default=None, objects={})
        )
        self._config = types_namespace(
            width=width, height=height, max_disappeared=25, stationary=stationary
        )
        self.reset()

    def reset(self) -> None:
        self._tracker = self._module.ByteTracker(self._config)

    def update(self, detections: list[list[float]], width: int, height: int, t: float) -> int:
        converted = []
        for detection in detections:
            label = COCO_NAMES.get(int(detection[0]), f"class{int(detection[0])}")
            x1, y1, x2, y2 = box_px(detection, width, height)
            area = max(1, (x2 - x1) * (y2 - y1))
            ratio = (x2 - x1) / max(1, (y2 - y1))
            converted.append((label, detection[1], (x1, y1, x2, y2), area, ratio, (0, 0, width, height)))
        self._tracker.match_and_update("bench", t, converted)
        return len(self._tracker.tracked_objects)


def types_namespace(**values: Any) -> Any:
    import types

    return types.SimpleNamespace(**values)


# --------------------------------------------------------------------------
# backends: local gpu-worker code, or a remote gpu-worker over HTTP
# --------------------------------------------------------------------------


class LocalBackend:
    remote = False

    def __init__(self, registry: Any, models_mod: Any) -> None:
        self.registry = registry
        self.m = models_mod
        self.plate_split = True

    def detect(self, frame: np.ndarray, _jpeg: bytes | None = None) -> list[list[float]]:
        return self.registry.detect.detect(frame)

    def embed(self, crop_bgr: np.ndarray, _jpeg: bytes | None = None) -> list[float]:
        return self.registry.reid.embed(crop_bgr)

    def face(self, crop_bgr: np.ndarray, _jpeg: bytes | None = None) -> tuple[list[float] | None, float]:
        result = self.registry.face.analyze(crop_bgr)
        return result.face_embedding, result.face_score

    def plate_boxes(self, vehicle: np.ndarray) -> list[tuple[float, ...]]:
        anpr = self.registry.anpr
        boxes = [b for b in anpr._boxes(vehicle) if b[4] >= anpr.min_detection_score]
        return sorted(boxes, key=lambda box: box[4], reverse=True)

    def plate_read(self, vehicle: np.ndarray, box: tuple[float, ...]) -> str | None:
        plate_crop = pad_plate_crop(self.m, vehicle, box)
        return self.registry.anpr._read(plate_crop) if plate_crop is not None else None

    def plate(self, vehicle: np.ndarray, _jpeg: bytes | None = None) -> str | None:
        return self.registry.anpr.recognize(vehicle).plate


def pad_plate_crop(models_mod: Any, image: np.ndarray, box: tuple[float, ...]) -> np.ndarray | None:
    height, width = image.shape[:2]
    x1, y1, x2, y2, _ = box
    pad_x, pad_y = (x2 - x1) * models_mod.PLATE_PADDING, (y2 - y1) * models_mod.PLATE_PADDING
    left, top = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
    right, bottom = min(width, int(x2 + pad_x)), min(height, int(y2 + pad_y))
    if right - left < 2 or bottom - top < 2:
        return None
    return image[top:bottom, left:right]


# RunPod's proxy answers 403 to urllib's default "Python-urllib" agent
USER_AGENT = "highonswift-benchmark/1.0"


class RemoteBackend:
    remote = True
    plate_split = False

    def __init__(self, url: str, api_key: str | None) -> None:
        self.url = url.rstrip("/")
        self.api_key = api_key
        self.server_ms: dict[str, list[float]] = {}

    def _post(self, path: str, image_jpeg: bytes, fields: dict[str, str] | None = None) -> dict[str, Any]:
        boundary = uuid.uuid4().hex
        parts = [
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="f.jpg"\r\n'
            "Content-Type: image/jpeg\r\n\r\n".encode()
            + image_jpeg
            + b"\r\n"
        ]
        for name, value in (fields or {}).items():
            parts.append(
                f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
            )
        parts.append(f"--{boundary}--\r\n".encode())
        headers = {"Content-Type": f"multipart/form-data; boundary={boundary}", "User-Agent": USER_AGENT}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        request = urllib.request.Request(
            f"{self.url}{path}", data=b"".join(parts), headers=headers, method="POST"
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.loads(response.read())
        if "latency_ms" in payload:
            self.server_ms.setdefault(path, []).append(float(payload["latency_ms"]))
        return payload

    def health(self) -> dict[str, Any]:
        headers = {"User-Agent": USER_AGENT}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        request = urllib.request.Request(f"{self.url}/health", headers=headers)
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read())

    def detect(self, _frame: np.ndarray, jpeg_bytes: bytes | None = None) -> list[list[float]]:
        return self._post("/infer/detect", jpeg_bytes or jpeg(_frame))["detections"]

    def embed(self, crop_bgr: np.ndarray, jpeg_bytes: bytes | None = None) -> list[float]:
        return self._post("/infer/reid", jpeg_bytes or jpeg(crop_bgr))["embedding"]

    def face(self, crop_bgr: np.ndarray, jpeg_bytes: bytes | None = None) -> tuple[list[float] | None, float]:
        payload = self._post("/infer/face", jpeg_bytes or jpeg(crop_bgr))
        return payload["face_embedding"], payload["face_score"]

    def plate(self, vehicle: np.ndarray, jpeg_bytes: bytes | None = None) -> str | None:
        return self._post("/infer/anpr", jpeg_bytes or jpeg(vehicle))["plate"]


# --------------------------------------------------------------------------
# input pools built from real frames
# --------------------------------------------------------------------------


def build_pools(backend: Any, media: dict[str, Any], models_mod: Any | None) -> dict[str, Any]:
    """Frames, detections, person crops, vehicle crops, faces and plate crops."""
    pools: dict[str, Any] = {}
    for kind in ("person", "vehicle"):
        frames = media[f"{kind}_frames"]
        detections = [backend.detect(f, jpeg(f)) for f in frames]
        pools[f"{kind}_detections"] = detections
    persons, vehicles = [], []
    for frame, dets in zip(media["person_frames"], pools["person_detections"], strict=True):
        h, w = frame.shape[:2]
        for det in dets:
            if int(det[0]) == PERSON_CLASS and det[1] >= 0.4:
                c = crop(frame, box_px(det, w, h))
                if c is not None and c.shape[0] >= 120:
                    persons.append(c)
    for frame, dets in zip(media["vehicle_frames"], pools["vehicle_detections"], strict=True):
        h, w = frame.shape[:2]
        for det in dets:
            if int(det[0]) in VEHICLE_CLASSES and det[1] >= 0.4:
                c = crop(frame, box_px(det, w, h))
                if c is not None:
                    vehicles.append(c)
    synthetic_note = []
    if not persons:
        persons = [c for c in synthetic_frames(20, 160, 360)]
        synthetic_note.append("person crops")
    if not vehicles:
        vehicles = [c for c in synthetic_frames(20, 480, 360)]
        synthetic_note.append("vehicle crops")
    pools["persons"], pools["vehicles"] = persons, vehicles
    pools["synthetic_parts"] = synthetic_note
    return pools


def head_of(person: np.ndarray, models_mod: Any) -> np.ndarray:
    return person[: max(1, int(person.shape[0] * models_mod.HEAD_FRACTION))]


# --------------------------------------------------------------------------
# per-model benchmarks (local)
# --------------------------------------------------------------------------


def row(name: str, device: str, provider: str, stats: dict[str, float] | None, notes: str) -> dict[str, Any]:
    return {"model": name, "device": device, "provider": provider, "stats": stats, "notes": notes}


def device_of(provider: str | None) -> str:
    return "GPU" if provider and "CUDA" in provider or provider and "Tensorrt" in provider else "CPU"


def benchmark_local_models(
    models_mod: Any, registry: Any, media: dict[str, Any], pools: dict[str, Any], args: Any, tag: str, models_dir: Path
) -> list[dict[str, Any]]:
    status = registry.status()
    rows: list[dict[str, Any]] = []
    persons, vehicles = pools["persons"], pools["vehicles"]
    frames = media["person_frames"] + media["vehicle_frames"]
    w, i = args.warmup, args.iterations

    def add(key: str, label: str, filename: str, fn: Any, pool: list[Any], notes: str) -> None:
        state = status.get(key, {})
        if not state.get("loaded") or not pool:
            rows.append(row(f"{label} ({tag})", "-", "-", None, f"not loaded or no inputs ({filename})"))
            return
        provider = state["provider"] or "unknown"
        stats = measure(fn, pool, w, i)
        rows.append(row(f"{label} ({tag})", device_of(provider), provider, stats, f"{notes} ({filename}, {size_mb(models_dir / filename):.2f} MB)"))

    add("detect", "YOLOX-s Object Detection", models_mod.DETECT_FILE, registry.detect.detect, frames,
        f"input 640x640, source frames {frames[0].shape[1]}x{frames[0].shape[0]}; resize + decode + NMS included")
    reid_file = os.environ.get("REID_MODEL_FILE", ACTIVE_REID)
    add("reid", f"Person Re-ID {Path(reid_file).stem}", reid_file, registry.reid.embed, persons,
        "128x256 RGB crop, preprocessing included; the ACTIVE Re-ID model")

    detector = registry.face._detector
    heads = [head_of(p, models_mod) for p in persons]
    add("face_detection", "Face Detection YuNet", models_mod.FACE_DETECTOR_FILE,
        lambda h: models_mod.detect_best_face(detector, h), heads,
        f"head area (top 35%) of {len(heads)} real person crops")

    # SFace needs a face: use real detections, else the template on a real head
    faces: list[tuple[np.ndarray, np.ndarray]] = []
    if detector is not None:
        for person, head in zip(persons, heads, strict=True):
            found = models_mod.detect_best_face(detector, head)
            if found is not None and found[-1] >= registry.face.score_threshold:
                faces.append((person, found[4:14]))
    face_note = (
        f"align (Umeyama) + 112x112 embedding on {len(faces)} real detected "
        f"face{'s' if len(faces) != 1 else ''}"
        + (" (few faces in the test video)" if len(faces) < 10 else "")
    )
    if not faces:
        template = models_mod.SFACE_TEMPLATE
        for head in heads:
            scale = head.shape[1] / 112.0
            faces.append((head, (template * scale).reshape(-1)))
        face_note = "no face found in the test video: SFace timed on a head crop with template landmarks (timing does not depend on pixel content)"
    add("face_recognition", "Face Recognition SFace", models_mod.FACE_RECOGNIZER_FILE,
        lambda pair: registry.face._embed(pair[0], pair[1]), faces, face_note)

    anpr = registry.anpr
    if anpr.loaded:
        det_provider = status["plate_detector"]["provider"] or "unknown"
        ocr_provider = status["plate_ocr"]["provider"] or "unknown"
        plates = []
        for vehicle in vehicles:
            boxes = sorted(anpr._boxes(vehicle), key=lambda b: b[4], reverse=True)
            if boxes:
                c = pad_plate_crop(models_mod, vehicle, boxes[0])
                if c is not None:
                    plates.append(c)
        read_hits = sum(1 for v in vehicles if anpr.recognize(v).plate)
        both = measure(lambda v: anpr.recognize(v), vehicles, w, i)
        det_only = measure(lambda v: anpr._boxes(v), vehicles, w, i)
        sizes = size_mb(models_dir / models_mod.PLATE_DETECTOR_FILE) + size_mb(models_dir / PLATE_OCR_FILE)
        rows.append(row(f"Plate Detection + OCR ({tag})", device_of(det_provider), f"{det_provider} + {ocr_provider}", both,
                        f"recognize() incl. normalize_plate; valid plate in {read_hits}/{len(vehicles)} vehicle crops (plate_detector.onnx + {PLATE_OCR_FILE}, {sizes:.2f} MB)"))
        rows.append(row(f"  Plate Detector ({tag})", device_of(det_provider), det_provider, det_only,
                        f"384x384 resize + inference + box decode (plate_detector.onnx, {size_mb(models_dir / models_mod.PLATE_DETECTOR_FILE):.2f} MB)"))
        if plates:
            ocr = measure(anpr._read, plates, w, i)
            rows.append(row(f"  fast-plate-ocr ({tag})", device_of(ocr_provider), ocr_provider, ocr,
                            f"{models_mod.DEFAULT_OCR_MODEL} on the best detector box of {len(plates)} real vehicle crops, any score ({PLATE_OCR_FILE}, {size_mb(models_dir / PLATE_OCR_FILE):.2f} MB)"))
    else:
        rows.append(row(f"Plate Detection + OCR ({tag})", "-", "-", None, "plate_detector.onnx or OCR model not loaded"))
    return rows


def benchmark_other_osnet(models_mod: Any, models_dir: Path, pools: dict[str, Any], args: Any, tag: str, skip: str) -> list[dict[str, Any]]:
    """The other OSNet files on disk, for comparison with the active one."""
    rows = []
    for path in sorted(models_dir.glob("osnet*.onnx")):
        if path.name == skip:
            continue
        model = models_mod.ReIdModel(models_mod.load_session(path), path.stem)
        if not model.loaded:
            continue
        stats = measure(model.embed, pools["persons"], args.warmup, args.iterations)
        rows.append(row(f"  Re-ID alternative {path.stem} ({tag})", device_of(model.provider), model.provider or "unknown", stats,
                        f"not the active model ({path.name}, {size_mb(path):.2f} MB)"))
    return rows


def benchmark_bytetrack(module: Any, media: dict[str, Any], pools: dict[str, Any], args: Any) -> dict[str, Any]:
    frames = media["person_frames"]
    detections = pools["person_detections"]
    height, width = frames[0].shape[:2]
    tracker = Tracker(module, width, height)
    counts = [len(d) for d in detections]
    samples: list[float] = []
    for step in range(args.warmup + args.iterations):
        index = step % len(detections)
        if index == 0:
            tracker.reset()
        started = time.perf_counter()
        tracker.update(detections[index], width, height, step / 10.0)
        elapsed = (time.perf_counter() - started) * 1000.0
        if step >= args.warmup:
            samples.append(elapsed)
    return row("ByteTrack Update (CPU tracking per frame)", "CPU", "NumPy/SciPy (CPU)", summarize(samples),
               f"{statistics.fmean(counts):.1f} detections/frame from real YOLOX output; real byte_tracker.py with frigate.config and the IoU helper stubbed")


def benchmark_edge_paths(models_dir: Path, pools: dict[str, Any], media: dict[str, Any], args: Any) -> list[dict[str, Any]]:
    """The code the edge itself runs: always CPU."""
    rows = []
    import reid
    import face_hidden
    import anpr as edge_anpr

    reid_file = os.environ.get("REID_MODEL_FILE", ACTIVE_REID)
    embedder = reid.OSNetEmbedder(models_dir / reid_file)
    crops = [jpeg(c) for c in pools["persons"]]
    if embedder.enabled:
        rows.append(row("Person Re-ID, edge OSNetEmbedder (JPEG bytes in)", "CPU", "CPUExecutionProvider (1 intra-op thread)",
                        measure(embedder.embed, crops, args.warmup, args.iterations),
                        f"reid.py as the edge runs it: JPEG decode + preprocessing included ({reid_file})"))
    hidden = face_hidden.FaceHiddenDetector(models_dir / "face_detection_yunet_2023mar.onnx")
    if hidden.enabled:
        heads = [c[: max(1, int(c.shape[0] * face_hidden.HEAD_FRACTION))] for c in pools["persons"]]
        rows.append(row("Face Detection YuNet, edge cv2.FaceDetectorYN", "CPU",
                        f"OpenCV DNN (default backend, CPU target; OpenCV CUDA devices: {cv2.cuda.getCudaEnabledDeviceCount() if hasattr(cv2, 'cuda') else 0})",
                        measure(hidden._detect_faces, heads, args.warmup, args.iterations),
                        "face_hidden.py as the edge runs it (face_detection_yunet_2023mar.onnx)"))
    recognizer = edge_anpr.PlateRecognizer(
        models_dir / "plate_detector.onnx",
        ocr_onnx_path=models_dir / PLATE_OCR_FILE,
        ocr_config_path=models_dir / "cct_xs_v2_global_plate_config.yaml",
    )
    if recognizer.enabled:
        rows.append(row("Plate Detection + OCR, edge PlateRecognizer", "CPU", "CPUExecutionProvider (2 threads) + fast-plate-ocr (cpu)",
                        measure(recognizer.recognize, pools["vehicles"], args.warmup, args.iterations),
                        "anpr.py as the edge runs it, incl. normalize_plate"))
    return rows


# --------------------------------------------------------------------------
# remote per-model benchmarks
# --------------------------------------------------------------------------


def benchmark_remote_models(backend: RemoteBackend, media: dict[str, Any], pools: dict[str, Any], args: Any) -> list[dict[str, Any]]:
    health = backend.health()
    rows = []
    frames = media["person_frames"] + media["vehicle_frames"]
    plan = [
        ("detect", "YOLOX-s Object Detection", "/infer/detect", lambda f: backend.detect(f, jpeg(f)), frames),
        ("reid", "Person Re-ID", "/infer/reid", lambda c: backend.embed(c, jpeg(c)), pools["persons"]),
        ("face_detection", "Face Detection + Recognition (YuNet + SFace)", "/infer/face", lambda c: backend.face(c, jpeg(c)), pools["persons"]),
        ("plate_detector", "Plate Detection + OCR", "/infer/anpr", lambda v: backend.plate(v, jpeg(v)), pools["vehicles"]),
    ]
    for key, label, path, fn, pool in plan:
        state = health["models"].get(key, {})
        if not state.get("loaded"):
            rows.append(row(f"{label} (remote)", "-", "-", None, "not loaded on the worker"))
            continue
        backend.server_ms.pop(path, None)
        stats = measure(fn, pool, args.warmup, args.iterations)
        server = backend.server_ms.get(path, [])[args.warmup:]
        provider = state["provider"] or "unknown"
        extra = ""
        if key == "plate_detector":
            ocr = health["models"].get("plate_ocr", {}).get("provider")
            provider = f"{provider} + {ocr}"
        if key == "face_detection":
            rec = health["models"].get("face_recognition", {}).get("provider")
            provider = f"{provider} + {rec}"
        if server:
            extra = f"; server-side compute {statistics.fmean(server):.1f} ms mean, the rest is JPEG encode, upload, the worker's JPEG decode and the network"
            if stats:
                stats["server_mean_ms"] = round(statistics.fmean(server), 2)
        rows.append(row(f"{label} (remote)", device_of(provider), provider, stats,
                        f"HTTP round trip from this machine, JPEG upload included{extra}"))
    return rows


def measure_rtt(backend: RemoteBackend, count: int = 20) -> dict[str, Any]:
    """Round trip of a tiny GET /health: the network and proxy cost with no inference and no upload."""
    times = []
    for _ in range(count):
        started = time.perf_counter()
        backend.health()
        times.append((time.perf_counter() - started) * 1000)
    times.sort()
    return {"n": count, "min": round(times[0], 1), "median": round(statistics.median(times), 1),
            "p95": round(times[max(0, int(0.95 * count) - 1)], 1), "note": f"{count} GET /health calls made by the script before the timed runs"}


def server_ms_of(entry: dict[str, Any] | None) -> float | None:
    """Server-side compute of a remote row: stored by newer runs, else read from its note."""
    if not entry or not entry["stats"]:
        return None
    if "server_mean_ms" in entry["stats"]:
        return entry["stats"]["server_mean_ms"]
    found = re.search(r"server-side compute ([\d.]+) ms", entry["notes"])
    return float(found.group(1)) if found else None


# --------------------------------------------------------------------------
# end-to-end pipelines
# --------------------------------------------------------------------------


class Steps:
    """Per-step timings of one pipeline over many iterations."""

    def __init__(self) -> None:
        self.names: list[str] = []
        self.samples: dict[str, list[float]] = {}
        self.totals: list[float] = []
        self.iterations = 0
        self.skipped = 0

    def time(self, name: str, fn: Any, record: dict[str, float]) -> Any:
        started = time.perf_counter()
        result = fn()
        record[name] = record.get(name, 0.0) + (time.perf_counter() - started) * 1000.0
        return result

    def add(self, record: dict[str, float]) -> None:
        for name, value in record.items():
            if name not in self.samples:
                self.names.append(name)
                self.samples[name] = []
            self.samples[name].append(value)
        self.totals.append(sum(record.values()))

    def report(self) -> dict[str, Any]:
        return {
            "steps": [
                {"step": name, "mean_ms": statistics.fmean(self.samples[name]), "ran": len(self.samples[name])}
                for name in self.names
            ],
            "total": summarize(self.totals) if self.totals else None,
            "iterations": self.iterations,
            "skipped": self.skipped,
        }


def seed_store(store: Any, reid_dim: int, face_dim: int, count: int) -> None:
    """A realistic history for the matcher: count sightings of count/4 people."""
    from reid import embedding_to_blob

    rng = np.random.default_rng(1)
    now = datetime.now(UTC)
    people = [store.create_person((now - timedelta(minutes=29)).strftime("%Y-%m-%dT%H:%M:%S.000Z"), "cam1") for _ in range(max(1, count // 4))]
    for n in range(count):
        seen = (now - timedelta(seconds=n * (1700.0 / count) + 5)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
        body = rng.standard_normal(reid_dim).astype(np.float32)
        face = rng.standard_normal(face_dim).astype(np.float32)
        store.add_sighting(
            person_id=people[n % len(people)], camera=CAMERAS[n % 3], event_id=f"seed-{n}", seen_at_utc=seen,
            ended_at_utc=seen, embedding_blob=embedding_to_blob(body / np.linalg.norm(body)),
            face_embedding_blob=embedding_to_blob(face / np.linalg.norm(face)), face_score=0.8, matched_by="new",
        )


def pick(detections: list[list[float]], classes: set[int]) -> list[float] | None:
    candidates = [d for d in detections if int(d[0]) in classes and d[1] >= 0.4]
    return max(candidates, key=lambda d: (d[5] - d[3]) * (d[4] - d[2]) * d[1]) if candidates else None


def benchmark_pipelines(
    backend: Any, models_mod: Any, bytetrack: Any, media: dict[str, Any], pools: dict[str, Any], args: Any, db_path: Path
) -> dict[str, Any]:
    import reid
    import store as store_mod
    from anpr import normalize_plate

    db = store_mod.LogStore(db_path)
    matcher = reid.CrossCameraMatcher(db)
    sample_embedding = backend.embed(pools["persons"][0], jpeg(pools["persons"][0]))
    seed_store(db, len(sample_embedding), 128, args.seed_sightings)
    results: dict[str, Any] = {"seeded_sightings": args.seed_sightings}
    total = args.warmup + args.iterations

    # --- person -----------------------------------------------------------
    frames = media["person_frames"]
    dets = pools["person_detections"]
    order = [k for k in range(len(frames)) if pick(dets[k], {PERSON_CLASS}) and (pick(dets[k], {PERSON_CLASS}))[5] > 0]
    tall = []
    for k in order:
        det = pick(dets[k], {PERSON_CLASS})
        height, width = frames[k].shape[:2]
        if (det[4] - det[2]) * height >= 120:
            tall.append(k)
    order = tall or order or list(range(len(frames)))
    steps = Steps()
    height, width = frames[0].shape[:2]
    tracker = Tracker(bytetrack, width, height)
    for n in range(total):
        k = order[n % len(order)]
        if n % len(order) == 0:
            tracker.reset()
        record: dict[str, float] = {}
        frame = frames[k]

        def encode_decode() -> tuple[bytes, np.ndarray]:
            data = jpeg(frame)
            return data, cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

        data, decoded = steps.time("JPEG encode + decode", encode_decode, record)
        found = steps.time("YOLOX-s detect", lambda: backend.detect(decoded, data), record)
        steps.time("ByteTrack update", lambda: tracker.update(found, width, height, n / 10.0), record)
        det = pick(found, {PERSON_CLASS})
        if det is None:
            if n >= args.warmup:
                steps.skipped += 1
            continue
        box = box_px(det, width, height)

        def tight_crop() -> tuple[bytes, np.ndarray] | None:
            person_jpeg = reid.crop_person(data, box)
            if person_jpeg is None:
                return None
            return person_jpeg, cv2.imdecode(np.frombuffer(person_jpeg, np.uint8), cv2.IMREAD_COLOR)

        cropped = steps.time("Tight crop + JPEG", tight_crop, record)
        if cropped is None:
            if n >= args.warmup:
                steps.skipped += 1
            continue
        person_jpeg, person = cropped
        face_embedding, face_score = steps.time("YuNet + SFace face", lambda: backend.face(person, person_jpeg), record)
        body = steps.time("OSNet Re-ID embed", lambda: backend.embed(person, person_jpeg), record)
        seen = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        steps.time("Hybrid matcher + SQLite", lambda: matcher.observe(
            body, camera=CAMERAS[n % 3], event_id=f"e2e-{uuid.uuid4().hex}", seen_at_utc=seen,
            face_embedding=face_embedding, face_score=face_score), record)
        if n >= args.warmup:
            steps.iterations += 1
            steps.add(record)
    results["person"] = steps.report()

    # --- vehicle ----------------------------------------------------------
    frames = media["vehicle_frames"]
    dets = pools["vehicle_detections"]
    order = [k for k in range(len(frames)) if pick(dets[k], set(VEHICLE_CLASSES))] or list(range(len(frames)))
    steps = Steps()
    height, width = frames[0].shape[:2]
    tracker = Tracker(bytetrack, width, height)
    no_plate = 0
    for n in range(total):
        k = order[n % len(order)]
        if n % len(order) == 0:
            tracker.reset()
        record = {}
        frame = frames[k]

        def encode_decode_v() -> tuple[bytes, np.ndarray]:
            data = jpeg(frame)
            return data, cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

        data, decoded = steps.time("JPEG encode + decode", encode_decode_v, record)
        found = steps.time("YOLOX-s detect", lambda: backend.detect(decoded, data), record)
        steps.time("ByteTrack update", lambda: tracker.update(found, width, height, n / 10.0), record)
        det = pick(found, set(VEHICLE_CLASSES))
        if det is None:
            if n >= args.warmup:
                steps.skipped += 1
            continue
        box = box_px(det, width, height)

        def vehicle_crop() -> tuple[bytes, np.ndarray] | None:
            region = crop(decoded, box)
            if region is None:
                return None
            data_v = jpeg(region)
            return data_v, cv2.imdecode(np.frombuffer(data_v, np.uint8), cv2.IMREAD_COLOR)

        cropped = steps.time("Vehicle crop + JPEG", vehicle_crop, record)
        if cropped is None:
            if n >= args.warmup:
                steps.skipped += 1
            continue
        vehicle_jpeg, vehicle = cropped
        plate = None
        if backend.plate_split:
            boxes = steps.time("Plate detector", lambda: backend.plate_boxes(vehicle), record)
            raw = None
            for plate_box in boxes:
                raw = steps.time("fast-plate-ocr", lambda: backend.plate_read(vehicle, plate_box), record)
                if raw:
                    plate = steps.time("normalize_plate()", lambda: normalize_plate(raw), record)
                    if plate:
                        break
            if not boxes and n >= args.warmup:
                no_plate += 1
        else:
            plate = steps.time("Plate detect + OCR + normalize (remote)", lambda: backend.plate(vehicle, vehicle_jpeg), record)
        if n >= args.warmup:
            steps.iterations += 1
            steps.add(record)
    report = steps.report()
    report["no_plate_box"] = no_plate
    results["vehicle"] = report
    db.close()
    return results


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------


def fmt(value: float | None, digits: int = 1) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def model_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| Model | Device (CPU/GPU) | Provider | Mean (ms/frame) | p50 (ms) | p95 (ms) | Throughput (FPS) | Notes |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        s = r["stats"]
        lines.append(
            f"| {r['model']} | {r['device']} | {r['provider']} | {fmt(s and s['mean_ms'])} | {fmt(s and s['p50_ms'])} | "
            f"{fmt(s and s['p95_ms'])} | {fmt(s and s['fps'])} | {r['notes']} |"
        )
    return lines


def pipeline_table(title: str, data: dict[str, Any], iterations: int) -> list[str]:
    lines = [f"### {title}", "", "| Step | Mean (ms) | Ran in |", "|---|---|---|"]
    for step in data["steps"]:
        lines.append(f"| {step['step']} | {step['mean_ms']:.2f} | {step['ran']}/{data['iterations'] + data['skipped']} |")
    total = data["total"]
    if total:
        lines.append(f"| **Total** | **{total['mean_ms']:.1f}** (p50 {total['p50_ms']:.1f}, p95 {total['p95_ms']:.1f}) | |")
    note = f"_{data['iterations'] + data['skipped']} measured iterations"
    note += (
        f"; {data['skipped']} found no target in the frame and stopped early (left out of the total)._"
        if data["skipped"]
        else "._"
    )
    lines += ["", note, ""]
    return lines


def find_row(rows: list[dict[str, Any]], prefix: str) -> dict[str, Any] | None:
    return next((r for r in rows if r["model"].strip().startswith(prefix)), None)


COMPARED = (
    ("YOLOX-s detect (640x640)", "YOLOX-s"),
    ("Person Re-ID (active OSNet)", "Person Re-ID"),
    ("Face detection (YuNet)", "Face Detection"),
    ("Face recognition (SFace)", "Face Recognition"),
    ("Plate detection + OCR", "Plate Detection + OCR"),
)


def mean_of(rows: list[dict[str, Any]], prefix: str) -> float | None:
    hit = find_row(rows, prefix)
    return hit["stats"]["mean_ms"] if hit and hit["stats"] else None


def summary_means(result: dict[str, Any]) -> dict[str, tuple[float | None, float | None]]:
    """label -> (GPU or remote mean ms, forced-CPU mean ms)."""
    models = result["models"]
    gpu_rows = models.get("auto") or models.get("remote") or []
    cpu_rows = models.get("cpu") or []
    out = {label: (mean_of(gpu_rows, prefix), mean_of(cpu_rows, prefix)) for label, prefix in COMPARED}
    bt = result.get("bytetrack")
    bt_mean = bt["stats"]["mean_ms"] if bt else None
    out["ByteTrack update"] = (bt_mean, bt_mean)
    pipes = result["pipelines"]
    for key, label in (("person", "Person E2E"), ("vehicle", "Vehicle ANPR E2E")):
        gpu = pipes.get("auto") or pipes.get("remote")
        cpu = pipes.get("cpu")
        out[label] = (
            gpu[key]["total"]["mean_ms"] if gpu and gpu[key]["total"] else None,
            cpu[key]["total"]["mean_ms"] if cpu and cpu[key]["total"] else None,
        )
    return out


LAPTOP_DOCKER = (
    "docker run --rm --gpus all --entrypoint bash -v \"${PWD}:/workspace/frigate:ro\" -v \"${PWD}\\project-docs:/out\" "
    "-w /workspace/frigate -e PYTHONPATH=/tmp/sp -e PYTHONDONTWRITEBYTECODE=1 highonswift-gpu-worker:latest "
    "-c \"pip install -q --no-deps --target /tmp/sp 'scipy>=1.11,<1.14' && python3 scripts/benchmark_models.py "
    "--report /out/Performance_Benchmark_Laptop.md --json-out /out/Performance_Benchmark_Laptop.json\""
)
REMOTE_DOCKER = (
    "# needs $env:INFERENCE_API_KEY (the Pod's key); it is passed by name, so it is not in the command line\n"
    "docker run --rm --entrypoint bash -e INFERENCE_API_KEY -e PYTHONPATH=/tmp/sp -e PYTHONDONTWRITEBYTECODE=1 "
    "-e BENCH_REMOTE_GPU=\"NVIDIA L4 24 GB\" -v \"${PWD}:/workspace/frigate:ro\" -v \"${PWD}\\project-docs:/out\" "
    "-w /workspace/frigate highonswift-gpu-worker:latest "
    "-c \"pip install -q --no-deps --target /tmp/sp 'scipy>=1.11,<1.14' && python3 scripts/benchmark_models.py "
    "--remote-url https://<pod-id>-8000.proxy.runpod.net --report /out/Performance_Benchmark_RunPod.md "
    "--json-out /out/Performance_Benchmark_RunPod.json --compare-json /out/Performance_Benchmark_Laptop.json\""
)


def reproduce_text(result: dict[str, Any]) -> str:
    """Commands that redo this run; both run in the worker image, whose NumPy and OpenCV the laptop run used."""
    if result["remote_url"]:
        return ("# against the RunPod worker, compared with the laptop run (the Pod must be running the l4-baked image)\n" + REMOTE_DOCKER)
    return "# local, in the GPU-worker image (CUDA and CPU). Pins scipy so the image's NumPy stays\n" + LAPTOP_DOCKER


def build_report(result: dict[str, Any], other: dict[str, Any] | None) -> str:
    env, args = result["env"], result["args"]
    gpu = env["gpu"]
    L: list[str] = []
    L += [f"# Performance Benchmark: {'Remote worker' if result['remote_url'] else 'Laptop CPU & GPU Baseline'}", ""]
    L += [f"Generated by `scripts/benchmark_models.py` on {env['started_utc']}. {args['warmup']} warmup + {args['iterations']} timed iterations per model, "
          "`time.perf_counter()`, one frame or crop per call (batch 1).", ""]
    L += ["## 1. Environment & Hardware Summary", "", "| Item | Value |", "|---|---|"]
    items = [
        ("OS", env["os"]),
        ("CPU", f"{env['cpu']} ({env['cores']} logical cores visible)"),
        ("RAM", env["ram"]),
        *([("GPU (client)", "none used: this machine only sends requests"),
           ("GPU (worker)", result.get("remote_gpu") or os.environ.get("BENCH_REMOTE_GPU") or "not reported by the worker")]
          if result["remote_url"] else
          [("GPU", f"{gpu['name']}, {gpu['vram_mb']} MiB VRAM, driver {gpu['driver']}" if gpu["vram_mb"] else gpu["name"])]),
        ("Python", env["python"]),
        ("onnxruntime", env["onnxruntime"]),
        ("ONNX providers available", ", ".join(env["providers"])),
        ("OpenCV", f"{env['opencv']} (CUDA devices: {env['opencv_cuda_devices']})"),
        ("NumPy", env["numpy"]),
        ("Git", f"`{env['branch']}` @ `{env['commit']}`"),
        ("Active Re-ID model", result["reid_file"]),
        ("Test media", f"person: {result['media']['person_source']}; vehicle: {result['media']['vehicle_source']}"
                       + (" (SYNTHETIC: no video found)" if result["media"]["synthetic"] else "")),
        ("Input pools", f"{result['pool_sizes']['persons']} person crops, {result['pool_sizes']['vehicles']} vehicle crops from real frames"
                        + (f" (synthetic fallback for: {', '.join(result['synthetic_parts'])})" if result["synthetic_parts"] else "")),
    ]
    if result["remote_url"]:
        items.append(("Remote worker", result["remote_url"]))
    if result.get("gpu_used_mb_after_load"):
        items.append(("GPU memory in use after loading every model", f"{result['gpu_used_mb_after_load']} MiB"))
    L += [f"| {k} | {v} |" for k, v in items] + [""]

    L += ["## 2. Per-Model Benchmark", "",
          "Device and Provider come from the live session (`session.get_providers()[0]`, or the worker's `/health`), never from what was requested.", ""]
    headings = {
        "auto": "### 2a. GPU-worker code path, CUDA when available",
        "cpu": "### 2b. GPU-worker code path forced to CPU",
        "remote": "### 2a. Remote worker over HTTP",
    }
    for mode, rows in result["models"].items():
        L += [headings.get(mode, f"### {mode}"), ""] + model_table(rows) + [""]
    if result.get("edge"):
        L += ["### 2c. Edge analytics-engine code path (always CPU)", ""] + model_table(result["edge"]) + [""]
    if result.get("bytetrack"):
        L += ["### 2d. ByteTrack", ""] + model_table([result["bytetrack"]]) + [""]

    L += ["## 3. End-to-End Pipeline Latency Breakdown", "",
          f"The matcher ran against a store seeded with {result['pipelines'][next(iter(result['pipelines']))]['seeded_sightings']} sightings. "
          "Frames pass through JPEG encode/decode as they do from the camera snapshot.", ""]
    for mode, data in result["pipelines"].items():
        label = {"auto": "CUDA", "cpu": "CPU", "remote": "remote worker"}.get(mode, mode)
        L += pipeline_table(f"Person E2E ({label})", data["person"], args["iterations"])
        L += pipeline_table(f"Vehicle ANPR E2E ({label})", data["vehicle"], args["iterations"])

    # comparison: the laptop run and the remote worker run, whichever is this one
    L += ["## 4. Laptop vs. RunPod L4 Comparison", ""]
    laptop, remote = (other, result) if result["remote_url"] else (result, other)
    laptop_m = summary_means(laptop) if laptop else {}
    remote_m = summary_means(remote) if remote else {}

    def cell(values: dict[str, Any], label: str, index: int) -> str:
        found = values.get(label, (None, None))[index]
        return "TBD" if found is None else f"{found:.1f} ms"

    if not remote:
        L += ["Mean ms per call, batch 1. The RunPod L4 columns stay `TBD` until the script has run against the worker "
              "(`--remote-url`) and one run's `--json-out` is given to the other's `--compare-json`.", ""]
    else:
        L += ["Mean ms per call, batch 1, the same frames and crops on both sides.", ""]
    if remote:
        remote_rows = remote["models"].get("remote", [])
        server = {  # label -> server-side compute of that call, from the worker's own latency_ms
            "YOLOX-s detect (640x640)": server_ms_of(find_row(remote_rows, "YOLOX-s")),
            "Person Re-ID (active OSNet)": server_ms_of(find_row(remote_rows, "Person Re-ID")),
            "Face detection (YuNet)": server_ms_of(find_row(remote_rows, "Face Detection")),
            "Plate detection + OCR": server_ms_of(find_row(remote_rows, "Plate Detection")),
        }
        # an E2E pass makes these calls in turn, so its compute is the sum of theirs
        parts = {"Person E2E": ("YOLOX-s detect (640x640)", "Face detection (YuNet)", "Person Re-ID (active OSNet)"),
                 "Vehicle ANPR E2E": ("YOLOX-s detect (640x640)", "Plate detection + OCR")}
        for label, names in parts.items():
            values = [server.get(n) for n in names]
            server[label] = sum(values) if all(v is not None for v in values) else None
        L += ["Both RunPod columns come from the same calls. **Compute** is the time the L4 spent on the inference itself "
              "(the worker's own `latency_ms`, comparable with the laptop GPU column). **Round trip** is what the client saw: "
              "JPEG encode, upload over this machine's internet link, the RunPod proxy, the worker's JPEG decode, inference and the reply.", ""]
        L += ["| Model / pipeline | Laptop GPU (CUDA) | Laptop CPU | RunPod L4 compute (`server_ms`) | RunPod L4 round trip |", "|---|---|---|---|---|"]
    else:
        L += ["| Model / pipeline | Laptop GPU (CUDA) | Laptop CPU | RunPod L4 |", "|---|---|---|---|"]
    for label in [*(name for name, _ in COMPARED), "ByteTrack update", "Person E2E", "Vehicle ANPR E2E"]:
        name = f"**{label}**" if label.endswith("E2E") else label
        remote_cell = cell(remote_m, label, 0)
        if label.startswith("Face recognition") and cell(remote_m, "Face detection (YuNet)", 0) != "TBD":
            remote_cell = "in the YuNet row"
        elif label.startswith("Face detection") and remote_cell != "TBD":
            remote_cell += " (YuNet + SFace)"
        if remote:
            compute = server.get(label)
            if label == "ByteTrack update":
                compute_cell, remote_cell = "n/a (runs on the client)", remote_cell
            elif label.startswith("Face recognition"):
                compute_cell = "in the YuNet row"
            elif compute is None:
                compute_cell = "TBD"
            else:
                compute_cell = f"{compute:.1f} ms" + (" (sum of its calls)" if label.endswith("E2E") else "") + (" (YuNet + SFace)" if label.startswith("Face detection") else "")
            L += [f"| {name} | {cell(laptop_m, label, 0)} | {cell(laptop_m, label, 1)} | {compute_cell} | {remote_cell} |"]
        else:
            L += [f"| {name} | {cell(laptop_m, label, 0)} | {cell(laptop_m, label, 1)} | {remote_cell} |"]
    L += [""]
    if remote and laptop:
        pairs = []
        for label in ("YOLOX-s detect (640x640)", "Person Re-ID (active OSNet)", "Face detection (YuNet)", "Plate detection + OCR"):
            on_laptop = laptop_m.get(label, (None, None))[0]
            if label.startswith("Face detection"):  # the worker's call does detection and recognition
                sface = laptop_m.get("Face recognition (SFace)", (None, None))[0]
                on_laptop = on_laptop + sface if on_laptop is not None and sface is not None else None
            if on_laptop and server.get(label):
                pairs.append(f"{label.replace(' (YuNet)', ' + recognition')} {on_laptop / server[label]:.1f}x ({server[label]:.1f} vs {on_laptop:.1f} ms)")
        if pairs:
            L += ["L4 compute against the laptop GPU (same code, batch 1; above 1x means the L4 was faster): " + "; ".join(pairs) + ". "
                  "The E2E rows are not ratioed: the laptop E2E includes in-process JPEG, tracking and matcher work that the compute sum leaves out.", ""]
    rtt = remote.get("network_rtt_ms") if remote else None
    if rtt:
        L += [f"Bare network cost with no inference and no upload (tiny `GET /health`): min {rtt['min']:.0f} ms, median {rtt['median']:.0f} ms, "
              f"p95 {rtt['p95']:.0f} ms over {rtt['n']} calls ({rtt['note']}). This machine to the RunPod proxy, so it depends on where the client is.", ""]

    L += ["## 5. Key Observations", ""] + observations(result) + [""]
    L += ["## 6. Reproduce", "", "```powershell", reproduce_text(result), "```", ""]
    return "\n".join(L)


def observations(result: dict[str, Any]) -> list[str]:
    out = []
    models = result["models"]
    for mode, rows in models.items():
        measured = [r for r in rows if r["stats"]]
        if mode == "auto" or mode == "remote":
            gpu_rows = [r for r in measured if r["device"] == "GPU"]
            cpu_rows = [r for r in measured if r["device"] == "CPU"]
            if gpu_rows:
                out.append(f"- **Ran on the GPU** (live provider check): " + "; ".join(sorted({r['model'].strip().split(' (')[0] + ' = ' + r['provider'] for r in gpu_rows})) + ".")
            if cpu_rows:
                out.append(f"- **Fell back to CPU although CUDA was requested:** " + "; ".join(sorted({r['model'].strip().split(' (')[0] + ' = ' + r['provider'] for r in cpu_rows})) + ".")
            elif gpu_rows:
                out.append("- **No fallback:** every model session in the CUDA run reported a CUDA provider, none dropped to CPU.")
    if "remote" in models:
        split = [(r["model"].replace(" (remote)", ""), server_ms_of(r), r["stats"]["mean_ms"]) for r in models["remote"] if r["stats"]]
        split = [s for s in split if s[1] is not None]
        if split:
            out.append("- **The round trip is mostly network, not GPU:** " + "; ".join(
                f"{name} {compute:.1f} ms of compute inside a {total:.0f} ms round trip ({100 * compute / total:.0f}%)" for name, compute, total in split) + ".")
        rtt = result.get("network_rtt_ms")
        if rtt:
            out.append(f"- **Network floor:** an empty `GET /health` already takes {rtt['median']:.0f} ms (median, p95 {rtt['p95']:.0f} ms) from this machine to the RunPod proxy, "
                       "before any image is sent. The rest of each round trip is most likely the JPEG upload over this machine's uplink (not measured separately). "
                       "Judge the L4 by the compute column; the round trip says how this client's internet link and the proxy behave, "
                       "and an edge box in a better-connected site would see a different number.")
    if "auto" in models and "cpu" in models:
        speedups = []
        for a in models["auto"]:
            c = find_row(models["cpu"], a["model"].strip().split(" (")[0])
            if a["stats"] and c and c["stats"] and "alternative" not in a["model"]:
                speedups.append((c["stats"]["mean_ms"] / a["stats"]["mean_ms"], a["model"].strip().split(" (")[0], a["stats"]["mean_ms"], c["stats"]["mean_ms"]))
        if speedups:
            speedups.sort(reverse=True)
            out.append("- **GPU speed-up over CPU (same code, batch 1):** " + "; ".join(f"{name} {x:.1f}x ({g:.1f} vs {c:.1f} ms)" for x, name, g, c in speedups) + ". Near 1x means launch and transfer overhead is as large as the compute; below 1x means the CPU was faster.")
    for mode, data in result["pipelines"].items():
        label = {"auto": "CUDA", "cpu": "CPU", "remote": "remote"}.get(mode, mode)
        for key, name in (("person", "Person"), ("vehicle", "Vehicle ANPR")):
            d = data[key]
            if not d["total"] or not d["steps"]:
                continue
            top = max(d["steps"], key=lambda s: s["mean_ms"])
            out.append(f"- **{name} E2E ({label}) bottleneck:** {top['step']} at {top['mean_ms']:.1f} ms, {100 * top['mean_ms'] / d['total']['mean_ms']:.0f}% of the {d['total']['mean_ms']:.1f} ms mean total (p95 {d['total']['p95_ms']:.1f} ms).")
    if "cpu" in models and "cpu" in result["pipelines"]:
        alone = find_row(models["cpu"], "YOLOX-s")
        step = next((x for x in result["pipelines"]["cpu"]["person"]["steps"] if x["step"] == "YOLOX-s detect"), None)
        if alone and alone["stats"] and step and step["mean_ms"] > 1.3 * alone["stats"]["mean_ms"]:
            out.append(
                f"- **CPU models slow each other down:** YOLOX-s takes {alone['stats']['mean_ms']:.1f} ms alone but {step['mean_ms']:.1f} ms inside the CPU pipeline "
                f"({step['mean_ms'] / alone['stats']['mean_ms']:.1f}x), most likely because each ONNX session runs its own thread pool over the same {result['env']['cores']} cores when the models run back to back in one process (alternating YOLOX-s and Re-ID alone in a loop doubled both). "
                "Use the pipeline totals, not the sum of the isolated rows, to size a CPU-only worker.")
    if result.get("edge"):
        out.append("- **Edge code path (always CPU):** " + "; ".join(f"{r['model']} {r['stats']['mean_ms']:.1f} ms" for r in result["edge"] if r["stats"]) + ".")
    if result.get("bytetrack"):
        alone = result["bytetrack"]["stats"]["mean_ms"]
        worst = max(
            ((st["mean_ms"], mode, key) for mode, data in result["pipelines"].items() for key in ("person", "vehicle")
             for st in data[key]["steps"] if st["step"] == "ByteTrack update"),
            default=(alone, "", ""),
        )
        extra = f" (up to {worst[0]:.1f} ms inside the {worst[1]} {worst[2]} pipeline, where other CPU models compete for the cores)" if worst[0] > 3 * alone else ""
        out.append(f"- **Tracking is cheap:** ByteTrack costs {alone:.2f} ms per frame on the CPU on its own{extra}.")
    veh = result["pipelines"].get("auto") or result["pipelines"].get("remote")
    if veh and veh["vehicle"].get("no_plate_box"):
        out.append(f"- **Vehicle path:** in {veh['vehicle']['no_plate_box']} of {veh['vehicle']['iterations']} timed iterations the plate detector found no plate above the score threshold, so OCR did not run.")
    if result["synthetic_parts"] or result["media"]["synthetic"]:
        out.append("- **Caveat:** synthetic inputs were used for part of this run, so detector outputs and the matcher load are not representative.")
    out.append("- **Caveat:** timings vary with laptop power and thermal state and with background load. Repeat the run before relying on a difference under about 30%.")
    return out


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--models-dir", type=Path, default=REPO / "models")
    parser.add_argument("--device", choices=("both", "auto", "cpu"), default="both",
                        help="auto = CUDA when onnxruntime has it; cpu = force CPU; both runs each")
    parser.add_argument("--remote-url", help="benchmark a running gpu-worker over HTTP instead")
    parser.add_argument("--api-key", default=os.environ.get("INFERENCE_API_KEY"), help="X-API-Key of the remote worker")
    parser.add_argument("--pool-frames", type=int, default=60, help="frames read from each video")
    parser.add_argument("--frame-stride", type=int, default=5, help="video frames between pool frames")
    parser.add_argument("--seed-sightings", type=int, default=300, help="sightings in the matcher's store")
    parser.add_argument("--report", type=Path, help="write the Markdown report here")
    parser.add_argument("--json-out", type=Path, help="write the raw results here")
    parser.add_argument("--from-json", type=Path, help="skip the run: render the report from a saved --json-out")
    parser.add_argument("--compare-json", type=Path, help="a --json-out of another run, for the comparison column")
    args = parser.parse_args()

    if args.from_json:
        saved = json.loads(args.from_json.read_text())
        other = json.loads(args.compare_json.read_text()) if args.compare_json else None
        report = build_report(saved, other)
        if args.report:
            args.report.write_text(report, encoding="utf-8")
        print(report)
        return 0

    random.seed(0)
    np.random.seed(0)
    os.environ.setdefault("REID_MODEL_FILE", ACTIVE_REID)
    for directory in (GPU_WORKER_DIR, ANALYTICS_DIR):
        sys.path.insert(0, str(directory))

    media = load_media(args)
    bytetrack = load_bytetracker()
    result: dict[str, Any] = {
        "env": environment(),
        "args": {"warmup": args.warmup, "iterations": args.iterations},
        "remote_url": args.remote_url,
        "reid_file": os.environ["REID_MODEL_FILE"],
        "media": {k: v for k, v in media.items() if not k.endswith("_frames")},
        "models": {},
        "pipelines": {},
    }
    scratch = Path(tempfile.mkdtemp(prefix="bench-"))
    try:
        if args.remote_url:
            backend = RemoteBackend(args.remote_url, args.api_key)
            pools = build_pools(backend, media, None)
            result["network_rtt_ms"] = measure_rtt(backend)
            result["remote_gpu"] = os.environ.get("BENCH_REMOTE_GPU", "")
            result["models"]["remote"] = benchmark_remote_models(backend, media, pools, args)
            models_mod = __import__("models")  # for constants only; no weights are loaded
            result["bytetrack"] = benchmark_bytetrack(bytetrack, media, pools, args)
            result["pipelines"]["remote"] = benchmark_pipelines(backend, models_mod, bytetrack, media, pools, args, scratch / "remote.db")
        else:
            import models as models_mod

            modes = ["auto", "cpu"] if args.device == "both" else [args.device]
            original = models_mod.preferred_providers
            for mode in modes:
                models_mod.preferred_providers = original if mode == "auto" else (lambda: [models_mod.CPU])
                registry = models_mod.load_models(args.models_dir)
                tag = "CUDA" if mode == "auto" and models_mod.CUDA in original() else "CPU"
                backend = LocalBackend(registry, models_mod)
                pools = build_pools(backend, media, models_mod)
                if mode == modes[0]:
                    result["gpu_used_mb_after_load"] = gpu_used_mb() if tag == "CUDA" else ""
                result["models"][mode] = benchmark_local_models(models_mod, registry, media, pools, args, tag, args.models_dir)
                result["models"][mode] += benchmark_other_osnet(models_mod, args.models_dir, pools, args, tag, os.environ["REID_MODEL_FILE"])
                if "bytetrack" not in result:
                    result["bytetrack"] = benchmark_bytetrack(bytetrack, media, pools, args)
                result["pipelines"][mode] = benchmark_pipelines(backend, models_mod, bytetrack, media, pools, args, scratch / f"{mode}.db")
            models_mod.preferred_providers = original
            result["edge"] = benchmark_edge_paths(args.models_dir, pools, media, args)
        result["pool_sizes"] = {"persons": len(pools["persons"]), "vehicles": len(pools["vehicles"])}
        result["synthetic_parts"] = pools["synthetic_parts"]
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    result["reproduce"] = (
        "# local, in the GPU-worker image (CUDA and CPU). Pins scipy so the image's NumPy stays\n"
        "docker run --rm --gpus all --entrypoint bash -v \"${PWD}:/workspace/frigate:ro\" "
        "-v \"${PWD}\\project-docs:/out\" -w /workspace/frigate -e PYTHONPATH=/tmp/sp -e PYTHONDONTWRITEBYTECODE=1 "
        "highonswift-gpu-worker:latest -c \"pip install -q --no-deps --target /tmp/sp 'scipy>=1.11,<1.14' "
        "&& python3 scripts/benchmark_models.py --report /out/Performance_Benchmark_Laptop.md "
        "--json-out /out/Performance_Benchmark_Laptop.json\"\n\n"
        "# the same frames against a running RunPod worker, compared with the laptop run\n"
        "python scripts/benchmark_models.py --remote-url https://<pod>-8000.proxy.runpod.net "
        "--api-key $env:INFERENCE_API_KEY --compare-json project-docs/Performance_Benchmark_Laptop.json "
        "--report project-docs/Performance_Benchmark_RunPod.md"
    )
    other = json.loads(args.compare_json.read_text()) if args.compare_json else None
    report = build_report(result, other)
    if args.json_out:
        args.json_out.write_text(json.dumps(result, indent=2, default=str))
    if args.report:
        args.report.write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
