"""Stateless GPU inference for objects, Re-ID, faces and number plates.

Each model takes one image. A missing or unreadable weight file leaves that
model unloaded and reported by /health, instead of stopping the server.
"""

import logging
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime
from PIL import Image

# The plate rules are the edge's, so both sides accept the same plates. The
# image copies anpr.py next to this file, a checkout finds it in the sidecar.
sys.path.append(str(Path(__file__).resolve().parent.parent / "analytics-engine"))
from anpr import normalize_plate  # noqa: E402

logger = logging.getLogger("gpu-worker.models")

DEFAULT_MODELS_DIR = "/workspace/models"
CUDA = "CUDAExecutionProvider"
CPU = "CPUExecutionProvider"

# REID_MODEL_FILE names another model, with the same input and output
REID_FILE = "osnet_x0_25.onnx"
FACE_DETECTOR_FILE = "face_detection_yunet_2023mar.onnx"
FACE_RECOGNIZER_FILE = "face_recognition_sface_2021dec.onnx"
PLATE_DETECTOR_FILE = "plate_detector.onnx"
DEFAULT_OCR_MODEL = "cct-xs-v2-global-model"

# the Re-ID model takes RGB crops of 128 wide by 256 high
REID_SIZE = (128, 256)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# the face settings match the edge's face_hidden.py
DEFAULT_MIN_PERSON_HEIGHT_PX = 120
DEFAULT_FACE_SCORE_THRESHOLD = 0.6
HEAD_FRACTION = 0.35
YUNET_STRIDES = (8, 16, 32)
# where SFace expects the eyes, nose tip and mouth corners in its 112x112 input
SFACE_SIZE = 112
SFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ]
)

# the plate settings match the edge's anpr.py
DEFAULT_MIN_PLATE_SCORE = 0.4
DEFAULT_PLATE_DETECTOR_SIZE = 384
PLATE_PADDING = 0.05

# the object detection settings match the edge's post_process_yolox
DETECT_FILE = "yolox_s.onnx"
DETECT_SIZE = 640
DETECT_STRIDES = (8, 16, 32)
DEFAULT_DETECT_SCORE_THRESHOLD = 0.2
DETECT_NMS_THRESHOLD = 0.4
MAX_DETECTIONS = 20

# a BGR plate crop in, its raw text out
ReadPlate = Callable[[np.ndarray], str | None]


def preferred_providers() -> list[str]:
    """CUDA first when this onnxruntime build has it, with the CPU behind it."""
    return [CUDA, CPU] if CUDA in onnxruntime.get_available_providers() else [CPU]


def preload_gpu_libraries() -> None:
    """Load CUDA and cuDNN from their pip packages, where onnxruntime can."""
    preload = getattr(onnxruntime, "preload_dlls", None)
    if preload is None or CUDA not in onnxruntime.get_available_providers():
        return
    try:
        preload()
    except Exception:
        logger.warning("Could not preload the CUDA libraries", exc_info=True)


def load_session(path: Path) -> Any:
    """An ONNX session on CUDA, else on the CPU. None when it cannot load."""
    if not path.is_file():
        logger.warning("%s not found, its model is disabled", path)
        return None
    providers = preferred_providers()
    attempts = [providers, [CPU]] if CUDA in providers else [providers]
    for attempt in attempts:
        try:
            session = onnxruntime.InferenceSession(str(path), providers=attempt)
        except Exception:
            logger.warning("Could not load %s on %s", path, attempt[0], exc_info=True)
            continue
        # onnxruntime itself drops to the CPU when the CUDA libraries fail
        if CUDA in providers and provider_of(session) != CUDA:
            logger.warning("%s is running on the CPU", path.name)
        return session
    return None


def provider_of(session: Any) -> str | None:
    return session.get_providers()[0] if session is not None else None


def l2_normalize(vector: Any) -> list[float]:
    """A flat float32 list of unit length. A zero vector stays zero."""
    flat = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(flat))
    if norm > 0.0:
        flat = (flat / norm).astype(np.float32)
    return flat.tolist()


class ReIdModel:
    """OSNet person embeddings."""

    def __init__(self, session: Any, name: str = Path(REID_FILE).stem) -> None:
        self._session = session
        # sent with every embedding: those of different models cannot be compared
        self.name = name

    @property
    def loaded(self) -> bool:
        return self._session is not None

    @property
    def provider(self) -> str | None:
        return provider_of(self._session)

    def embed(self, image: np.ndarray) -> list[float]:
        """The L2-normalized embedding of a BGR person crop."""
        rgb = Image.fromarray(np.ascontiguousarray(image[:, :, ::-1]))
        resized = rgb.resize(REID_SIZE, Image.Resampling.BILINEAR)
        pixels = np.asarray(resized, dtype=np.float32) / 255.0
        normalized = (pixels - IMAGENET_MEAN) / IMAGENET_STD
        tensor = np.ascontiguousarray(normalized.transpose(2, 0, 1)[np.newaxis])

        model_input = self._session.get_inputs()[0]
        # some exports only take a fixed number of images at a time, such as 16
        batch = model_input.shape[0]
        if isinstance(batch, int) and batch > 1:
            tensor = np.pad(tensor, ((0, batch - 1), (0, 0), (0, 0), (0, 0)))
        output = self._session.run(None, {model_input.name: tensor})[0]
        # the first row is the person, any others are padding
        return l2_normalize(output[:1])


def detect_best_face(session: Any, image: np.ndarray) -> np.ndarray | None:
    """YuNet's highest scoring face in a BGR image.

    Returns x, y, width, height, five landmarks as x and y, and the score, in
    image pixels. Decodes the raw outputs as OpenCV's FaceDetectorYN does.
    """
    model_input = session.get_inputs()[0]
    height, width = image.shape[:2]
    fixed_h, fixed_w = model_input.shape[2], model_input.shape[3]
    scale = 1.0
    if isinstance(fixed_h, int) and isinstance(fixed_w, int):
        # shrink to fit, never enlarge
        scale = min(1.0, fixed_w / width, fixed_h / height)
        if scale < 1.0:
            size = (max(1, int(width * scale)), max(1, int(height * scale)))
            image = cv2.resize(image, size)
        canvas_w, canvas_h = fixed_w, fixed_h
    else:
        canvas_w, canvas_h = -(-width // 32) * 32, -(-height // 32) * 32
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    canvas[: image.shape[0], : image.shape[1]] = image

    names = [
        f"{kind}_{stride}"
        for kind in ("cls", "obj", "bbox", "kps")
        for stride in YUNET_STRIDES
    ]
    tensor = canvas.transpose(2, 0, 1)[np.newaxis]
    outputs = dict(zip(names, session.run(names, {model_input.name: tensor})))

    best: np.ndarray | None = None
    for stride in YUNET_STRIDES:
        cls = np.clip(outputs[f"cls_{stride}"].reshape(-1), 0.0, 1.0)
        obj = np.clip(outputs[f"obj_{stride}"].reshape(-1), 0.0, 1.0)
        scores = np.sqrt(cls * obj)
        index = int(np.argmax(scores))
        if best is not None and scores[index] <= best[-1]:
            continue
        row, column = divmod(index, canvas_w // stride)
        dx, dy, dw, dh = outputs[f"bbox_{stride}"].reshape(-1, 4)[index]
        box_w, box_h = np.exp(dw) * stride, np.exp(dh) * stride
        left = (column + dx) * stride - box_w / 2
        top = (row + dy) * stride - box_h / 2
        points = outputs[f"kps_{stride}"].reshape(-1, 10)[index].reshape(5, 2)
        points = (points + (column, row)) * stride
        face = np.array([left, top, box_w, box_h, *points.reshape(-1)]) / scale
        best = np.append(face, scores[index])
    return best


def align_face(image: np.ndarray, landmarks: np.ndarray) -> np.ndarray | None:
    """Rotate, scale and shift a face onto SFace's template (Umeyama)."""
    points = landmarks.reshape(5, 2).astype(np.float64)
    source = points - points.mean(axis=0)
    target = SFACE_TEMPLATE - SFACE_TEMPLATE.mean(axis=0)
    variance = float((source**2).sum()) / len(points)
    if variance == 0.0:
        return None
    u, singular, vt = np.linalg.svd(target.T @ source / len(points))
    signs = np.array([1.0, np.sign(np.linalg.det(u @ vt))])
    rotation = u @ np.diag(signs) @ vt
    scale = float((singular * signs).sum()) / variance
    shift = SFACE_TEMPLATE.mean(axis=0) - scale * rotation @ points.mean(axis=0)
    matrix = np.column_stack([scale * rotation, shift])
    return cv2.warpAffine(image, matrix, (SFACE_SIZE, SFACE_SIZE))


@dataclass(frozen=True)
class FaceResult:
    face_hidden: bool
    face_detected: bool
    face_score: float
    # x, y, width, height in the uploaded image
    bbox: list[float] | None
    face_embedding: list[float] | None


class FaceModel:
    """YuNet face detection, with an SFace embedding of the face found."""

    def __init__(
        self,
        detector: Any,
        recognizer: Any,
        *,
        min_person_height_px: int = DEFAULT_MIN_PERSON_HEIGHT_PX,
        score_threshold: float = DEFAULT_FACE_SCORE_THRESHOLD,
    ) -> None:
        self._detector = detector
        self._recognizer = recognizer
        self.min_person_height_px = min_person_height_px
        self.score_threshold = score_threshold

    @property
    def loaded(self) -> bool:
        return self._detector is not None

    @property
    def provider(self) -> str | None:
        return provider_of(self._detector)

    @property
    def recognizer_loaded(self) -> bool:
        return self._recognizer is not None

    @property
    def recognizer_provider(self) -> str | None:
        return provider_of(self._recognizer)

    def analyze(
        self, image: np.ndarray, person_height_px: int | None = None
    ) -> FaceResult:
        """Look for a face in the head area of a BGR person crop.

        A person shorter than min_person_height_px is too small to judge, so is
        not reported as hiding their face. The height is the image's own unless
        person_height_px says otherwise.
        """
        height = image.shape[0] if person_height_px is None else person_height_px
        if height < self.min_person_height_px:
            return FaceResult(False, False, 0.0, None, None)

        head = image[: max(1, int(image.shape[0] * HEAD_FRACTION))]
        face = detect_best_face(self._detector, head)
        score = float(face[-1]) if face is not None else 0.0
        if face is None or score < self.score_threshold:
            return FaceResult(True, False, score, None, None)
        return FaceResult(
            False, True, score, face[:4].tolist(), self._embed(image, face[4:14])
        )

    def _embed(self, image: np.ndarray, landmarks: np.ndarray) -> list[float] | None:
        if self._recognizer is None:
            return None
        aligned = align_face(image, landmarks)
        if aligned is None:
            return None
        rgb = aligned[:, :, ::-1].transpose(2, 0, 1)[np.newaxis]
        name = self._recognizer.get_inputs()[0].name
        output = self._recognizer.run(None, {name: rgb.astype(np.float32)})[0]
        return l2_normalize(output[0])


@dataclass(frozen=True)
class PlateResult:
    # a valid Indian plate, None when the text read is not one
    plate: str | None
    raw_text: str | None
    # the plate detector's score for the box that was read
    confidence: float


class AnprModel:
    """Finds a number plate in a vehicle image and reads it."""

    def __init__(
        self,
        detector: Any,
        read_plate: ReadPlate | None,
        *,
        ocr_provider: str | None = None,
        min_detection_score: float = DEFAULT_MIN_PLATE_SCORE,
    ) -> None:
        self._detector = detector
        self._read = read_plate
        self.ocr_provider = ocr_provider
        self.min_detection_score = min_detection_score

    @property
    def loaded(self) -> bool:
        return self._detector is not None and self._read is not None

    @property
    def detector_loaded(self) -> bool:
        return self._detector is not None

    @property
    def detector_provider(self) -> str | None:
        return provider_of(self._detector)

    @property
    def ocr_loaded(self) -> bool:
        return self._read is not None

    def _boxes(self, image: np.ndarray) -> list[tuple[float, ...]]:
        """Detected plates as (x1, y1, x2, y2, score) in image pixels."""
        meta = self._detector.get_inputs()[0]
        shape = list(meta.shape)
        size_h = shape[2] if isinstance(shape[2], int) else DEFAULT_PLATE_DETECTOR_SIZE
        size_w = shape[3] if isinstance(shape[3], int) else DEFAULT_PLATE_DETECTOR_SIZE
        height, width = image.shape[:2]
        rgb = Image.fromarray(np.ascontiguousarray(image[:, :, ::-1]))
        resized = np.asarray(rgb.resize((size_w, size_h), Image.Resampling.BILINEAR))
        tensor = resized.transpose(2, 0, 1)[np.newaxis]
        if "float" in meta.type:
            tensor = tensor.astype(np.float32) / 255.0
        output = np.asarray(self._detector.run(None, {meta.name: tensor})[0])

        scale_x, scale_y = width / size_w, height / size_h
        boxes: list[tuple[float, ...]] = []
        for row in output.reshape(-1, output.shape[-1]):
            if row.shape[0] == 7:  # batch, box, class, score
                x1, y1, x2, y2, score = row[1], row[2], row[3], row[4], row[6]
            elif row.shape[0] == 6:  # box, score, class
                x1, y1, x2, y2, score = row[:5]
            else:
                raise ValueError(f"unsupported plate detector output {output.shape}")
            boxes.append(
                (
                    float(x1) * scale_x,
                    float(y1) * scale_y,
                    float(x2) * scale_x,
                    float(y2) * scale_y,
                    float(score),
                )
            )
        return boxes

    def recognize(self, image: np.ndarray) -> PlateResult:
        """The best valid plate in a BGR image.

        Without a valid one, the text of the best box that could be read.
        """
        height, width = image.shape[:2]
        unreadable = PlateResult(None, None, 0.0)
        boxes = sorted(
            (b for b in self._boxes(image) if b[4] >= self.min_detection_score),
            key=lambda box: box[4],
            reverse=True,
        )
        for x1, y1, x2, y2, score in boxes:
            pad_x, pad_y = (x2 - x1) * PLATE_PADDING, (y2 - y1) * PLATE_PADDING
            left, top = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
            right, bottom = min(width, int(x2 + pad_x)), min(height, int(y2 + pad_y))
            if right - left < 2 or bottom - top < 2:
                continue
            raw = self._read(image[top:bottom, left:right])
            if not raw:
                continue
            plate = normalize_plate(raw)
            if plate:
                return PlateResult(plate, raw, score)
            if unreadable.raw_text is None:
                unreadable = PlateResult(None, raw, score)
        return unreadable


def load_plate_reader(
    models_dir: Path, model_name: str = DEFAULT_OCR_MODEL
) -> tuple[ReadPlate | None, str | None]:
    """The fast-plate-ocr reader and the provider it runs on.

    Weights in models_dir are used under the names the library publishes them
    with, such as cct_xs_v2_global.onnx, as the edge keeps them.
    """
    stem = model_name.removesuffix("-model").replace("-", "_")
    onnx_path = models_dir / f"{stem}.onnx"
    config_path = models_dir / f"{stem}_plate_config.yaml"
    if onnx_path.is_file() != config_path.is_file():
        logger.warning("Plate OCR needs both %s and %s", onnx_path, config_path)
        return None, None
    providers = preferred_providers()
    attempts = [providers, [CPU]] if CUDA in providers else [providers]
    for attempt in attempts:
        try:
            from fast_plate_ocr import LicensePlateRecognizer

            if onnx_path.is_file():
                recognizer = LicensePlateRecognizer(
                    onnx_model_path=onnx_path,
                    plate_config_path=config_path,
                    providers=attempt,
                )
            else:
                # downloads the model on first use
                recognizer = LicensePlateRecognizer(model_name, providers=attempt)
        except Exception:
            logger.warning("Could not load plate OCR on %s", attempt[0], exc_info=True)
            continue

        # arrays must already be in the color mode the model was trained on
        wants_rgb = recognizer.config.image_color_mode == "rgb"

        def read(crop: np.ndarray) -> str | None:
            if wants_rgb:
                source = np.ascontiguousarray(crop[:, :, ::-1])
            else:
                source = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            return recognizer.run_one(source).plate

        return read, provider_of(recognizer.model)
    return None, None


def yolox_grid() -> tuple[np.ndarray, np.ndarray]:
    """The cell offset and the stride of each YOLOX anchor, in output order."""
    grids, strides = [], []
    for stride in DETECT_STRIDES:
        cells = DETECT_SIZE // stride
        columns, rows = np.meshgrid(np.arange(cells), np.arange(cells))
        grids.append(np.stack((columns, rows), axis=2).reshape(-1, 2))
        strides.append(np.full((cells * cells, 1), stride))
    return np.concatenate(grids), np.concatenate(strides)


class DetectModel:
    """YOLOX object detection."""

    def __init__(self, session: Any) -> None:
        self._session = session
        self._grid, self._strides = yolox_grid()

    @property
    def loaded(self) -> bool:
        return self._session is not None

    @property
    def provider(self) -> str | None:
        return provider_of(self._session)

    def detect(
        self,
        image: np.ndarray,
        score_threshold: float = DEFAULT_DETECT_SCORE_THRESHOLD,
    ) -> list[list[float]]:
        """The objects in a BGR image, highest score first, at most 20.

        Each is [class_id, score, y_min, x_min, y_max, x_max], the coordinates
        as fractions of the image. The whole image is resized to the model's
        square, so one that is not square is stretched.
        """
        # YOLOX takes BGR pixels of 0 to 255, not normalized
        resized = cv2.resize(image, (DETECT_SIZE, DETECT_SIZE))
        tensor = np.ascontiguousarray(
            resized.transpose(2, 0, 1)[np.newaxis], dtype=np.float32
        )
        name = self._session.get_inputs()[0].name
        predictions = self._session.run(None, {name: tensor})[0][0]

        scores = predictions[:, 4:5] * predictions[:, 5:]
        class_ids = scores.argmax(axis=1)
        scores = scores[np.arange(len(class_ids)), class_ids]
        # few anchors can pass, so only those are decoded and compared
        candidates = np.flatnonzero(scores > score_threshold)
        if candidates.size == 0:
            return []
        scores, class_ids = scores[candidates], class_ids[candidates]

        strides = self._strides[candidates]
        centres = (predictions[candidates, :2] + self._grid[candidates]) * strides
        sizes = np.exp(predictions[candidates, 2:4]) * strides
        corners = centres - sizes / 2
        kept = cv2.dnn.NMSBoxes(
            np.hstack((corners, sizes)).astype(np.float32),
            scores.astype(np.float32),
            score_threshold=score_threshold,
            nms_threshold=DETECT_NMS_THRESHOLD,
        )
        kept = np.asarray(kept, dtype=int).reshape(-1)[:MAX_DETECTIONS]

        # a box may reach past the image, the caller's coordinates may not
        boxes = np.hstack((corners, corners + sizes)) / DETECT_SIZE
        boxes = np.clip(boxes, 0.0, 1.0)
        return [
            [int(class_ids[i]), float(scores[i]), *boxes[i, [1, 0, 3, 2]].tolist()]
            for i in kept
        ]


@dataclass
class ModelRegistry:
    reid: ReIdModel
    face: FaceModel
    anpr: AnprModel
    detect: DetectModel

    def status(self) -> dict[str, dict[str, Any]]:
        """What is loaded, and on which execution provider."""
        entries = {
            "detect": (self.detect.loaded, self.detect.provider),
            "reid": (self.reid.loaded, self.reid.provider),
            "face_detection": (self.face.loaded, self.face.provider),
            "face_recognition": (
                self.face.recognizer_loaded,
                self.face.recognizer_provider,
            ),
            "plate_detector": (
                self.anpr.detector_loaded,
                self.anpr.detector_provider,
            ),
            "plate_ocr": (self.anpr.ocr_loaded, self.anpr.ocr_provider),
        }
        return {
            name: {"loaded": loaded, "provider": provider}
            for name, (loaded, provider) in entries.items()
        }


def load_models(models_dir: str | Path | None = None) -> ModelRegistry:
    """Load every model found in models_dir, else MODELS_DIR."""
    directory = Path(models_dir or os.environ.get("MODELS_DIR", DEFAULT_MODELS_DIR))
    preload_gpu_libraries()
    reid_file = os.environ.get("REID_MODEL_FILE") or REID_FILE
    detect_path = Path(os.environ.get("DETECT_MODEL_PATH") or directory / DETECT_FILE)
    plate_detector = load_session(directory / PLATE_DETECTOR_FILE)
    # the OCR model is not loaded, nor downloaded, when there is no detector
    read_plate, ocr_provider = (
        load_plate_reader(
            directory, os.environ.get("PLATE_OCR_MODEL", DEFAULT_OCR_MODEL)
        )
        if plate_detector is not None
        else (None, None)
    )
    return ModelRegistry(
        reid=ReIdModel(load_session(directory / reid_file), Path(reid_file).stem),
        face=FaceModel(
            load_session(directory / FACE_DETECTOR_FILE),
            load_session(directory / FACE_RECOGNIZER_FILE),
            min_person_height_px=int(
                os.environ.get("MIN_PERSON_HEIGHT_PX", DEFAULT_MIN_PERSON_HEIGHT_PX)
            ),
        ),
        anpr=AnprModel(plate_detector, read_plate, ocr_provider=ocr_provider),
        detect=DetectModel(load_session(detect_path)),
    )
