"""Automatic number plate recognition (ANPR) for Indian vehicle plates.

An ONNX plate detector finds the plate in a vehicle snapshot, fast-plate-ocr
(MIT, CPU) reads it, and normalize_plate() cleans and validates the text.
"""

import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

logger = logging.getLogger("analytics-engine.anpr")

DEFAULT_DETECTOR_PATH = "/models/plate_detector.onnx"
DEFAULT_OCR_MODEL = "cct-xs-v2-global-model"
DEFAULT_MIN_DETECTION_SCORE = 0.4
# used when the detector's input size is not fixed
DEFAULT_DETECTOR_SIZE = 384
# padding around a detected plate, as a fraction of its size
PLATE_PADDING = 0.05

# the lookup tables of the plates' own state and union territory codes
STATE_CODES = frozenset(
    {
        "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN",
        "GA", "GJ", "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD",
        "MH", "ML", "MN", "MP", "MZ", "NL", "OD", "OR", "PB", "PY",
        "RJ", "SK", "TG", "TN", "TR", "TS", "UA", "UK", "UP", "WB",
    }
)  # fmt: skip

# what OCR confuses, by what the position needs
LETTER_TO_DIGIT = {
    "O": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "G": "6",
    "B": "8",
}
DIGIT_TO_LETTER = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "5": "S",
    "6": "G",
    "8": "B",
}

# the Bharat series skips the letters I and O
BH_SERIES = re.compile(r"[A-HJ-NP-Z]{1,2}")
BH_FIRST_YEAR = 21

# a plate image in, boxes out as (x1, y1, x2, y2, score) in image pixels
PlateBox = tuple[float, float, float, float, float]
DetectPlates = Callable[[np.ndarray], Sequence[PlateBox]]
# a plate crop in, its raw text out
ReadPlate = Callable[[np.ndarray], str | None]


def _as_digits(text: str) -> str | None:
    """The text as digits, fixing look-alike letters. None if it cannot be."""
    fixed = [ch if ch.isdigit() else LETTER_TO_DIGIT.get(ch, "") for ch in text]
    return "".join(fixed) if all(fixed) else None


def _as_letters(text: str) -> str | None:
    """The text as letters, fixing look-alike digits. None if it cannot be."""
    fixed = [ch if ch.isalpha() else DIGIT_TO_LETTER.get(ch, "") for ch in text]
    return "".join(fixed) if all(fixed) else None


def _normalize_bharat_series(clean: str) -> str | None:
    """YY BH NNNN XX, such as 22BH1234AB."""
    if len(clean) not in (9, 10):
        return None
    year = _as_digits(clean[:2])
    marker = _as_letters(clean[2:4])
    number = _as_digits(clean[4:8])
    series = _as_letters(clean[8:])
    if year is None or number is None or series is None:
        return None
    if marker != "BH" or int(year) < BH_FIRST_YEAR or number == "0000":
        return None
    if not BH_SERIES.fullmatch(series):
        return None
    return f"{year} BH {number} {series}"


def _normalize_standard(clean: str) -> str | None:
    """SS NN XXX NNNN: state, district, one to three letters, four digits."""
    if not 9 <= len(clean) <= 11:
        return None
    state = _as_letters(clean[:2])
    district = _as_digits(clean[2:4])
    series = _as_letters(clean[4:-4])
    number = _as_digits(clean[-4:])
    if state is None or district is None or series is None or number is None:
        return None
    if state not in STATE_CODES or district == "00" or number == "0000":
        return None
    return f"{state} {district} {series} {number}"


def normalize_plate(raw_text: str) -> str | None:
    """Clean OCR text into an Indian plate, or None if it is not one.

    Whitespace and punctuation are dropped, and letters and digits that OCR
    mixes up are fixed by position: O and 0, I and 1, and a few more. Accepts
    standard plates and Bharat (BH) series plates:

        "tn-09 ab 1234" -> "TN 09 AB 1234"
        "22BH1234AB"    -> "22 BH 1234 AB"
    """
    if not isinstance(raw_text, str):
        return None
    clean = re.sub(r"[^A-Z0-9]", "", raw_text.upper())
    return _normalize_bharat_series(clean) or _normalize_standard(clean)


@dataclass(frozen=True)
class PlateReading:
    plate: str
    raw_text: str
    detection_score: float


class PlateRecognizer:
    """Finds and reads number plates in vehicle snapshots.

    Disabled with a warning when the plate detector weights or the OCR model
    are not available. Start-up never fails because of it.
    """

    def __init__(
        self,
        detector_path: str | Path = DEFAULT_DETECTOR_PATH,
        *,
        ocr_model: str = DEFAULT_OCR_MODEL,
        ocr_onnx_path: str | Path | None = None,
        ocr_config_path: str | Path | None = None,
        min_detection_score: float = DEFAULT_MIN_DETECTION_SCORE,
        detect_plates: DetectPlates | None = None,
        read_plate: ReadPlate | None = None,
    ) -> None:
        self.detector_path = Path(detector_path)
        self.ocr_model = ocr_model
        self.ocr_onnx_path = Path(ocr_onnx_path) if ocr_onnx_path else None
        self.ocr_config_path = Path(ocr_config_path) if ocr_config_path else None
        self.min_detection_score = min_detection_score
        self._detect = detect_plates or self._load_detector()
        # the OCR model is not loaded, nor downloaded, when there is no detector
        self._read = read_plate or (self._load_ocr() if self._detect else None)

    @property
    def enabled(self) -> bool:
        return self._detect is not None and self._read is not None

    def _load_detector(self) -> DetectPlates | None:
        if not self.detector_path.is_file():
            logger.warning(
                "ANPR is disabled: plate detector weights not found at %s. "
                "Mount plate_detector.onnx there to enable it.",
                self.detector_path,
            )
            return None
        try:
            import onnxruntime

            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = 2
            session = onnxruntime.InferenceSession(
                str(self.detector_path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
        except Exception:
            logger.warning(
                "ANPR is disabled: could not load %s",
                self.detector_path,
                exc_info=True,
            )
            return None

        meta = session.get_inputs()[0]
        shape = list(meta.shape)
        size_h = shape[2] if len(shape) == 4 and isinstance(shape[2], int) else None
        size_w = shape[3] if len(shape) == 4 and isinstance(shape[3], int) else None
        size_h = size_h or DEFAULT_DETECTOR_SIZE
        size_w = size_w or DEFAULT_DETECTOR_SIZE
        as_float = "float" in meta.type
        warned_layout = False

        def detect(image: np.ndarray) -> list[PlateBox]:
            nonlocal warned_layout
            height, width = image.shape[:2]
            rgb = Image.fromarray(np.ascontiguousarray(image[:, :, ::-1]))
            resized = np.asarray(
                rgb.resize((size_w, size_h), Image.Resampling.BILINEAR)
            )
            tensor = resized.transpose(2, 0, 1)[np.newaxis]
            tensor = tensor.astype(np.float32) / 255.0 if as_float else tensor
            output = np.asarray(session.run(None, {meta.name: tensor})[0])
            rows = output.reshape(-1, output.shape[-1])
            scale_x, scale_y = width / size_w, height / size_h
            boxes: list[PlateBox] = []
            for row in rows:
                if row.shape[0] == 7:  # batch, box, class, score
                    x1, y1, x2, y2, score = row[1], row[2], row[3], row[4], row[6]
                elif row.shape[0] == 6:  # box, score, class
                    x1, y1, x2, y2, score = row[:5]
                else:
                    if not warned_layout:
                        logger.warning(
                            "ANPR: unsupported detector output %s", output.shape
                        )
                        warned_layout = True
                    return []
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

        return detect

    def _load_ocr(self) -> ReadPlate | None:
        local = (self.ocr_onnx_path, self.ocr_config_path)
        if any(local) and not all(path and path.is_file() for path in local):
            logger.warning(
                "ANPR is disabled: OCR weights not found at %s and %s",
                self.ocr_onnx_path,
                self.ocr_config_path,
            )
            return None
        try:
            from fast_plate_ocr import LicensePlateRecognizer

            if all(local):
                recognizer = LicensePlateRecognizer(
                    onnx_model_path=self.ocr_onnx_path,
                    plate_config_path=self.ocr_config_path,
                    device="cpu",
                )
            else:
                # downloads the model on first use
                recognizer = LicensePlateRecognizer(self.ocr_model, device="cpu")
        except Exception:
            logger.warning(
                "ANPR is disabled: could not load the OCR model",
                exc_info=True,
            )
            return None

        # arrays must already be in the color mode the model was trained on
        wants_rgb = recognizer.config.image_color_mode == "rgb"

        def read(crop: np.ndarray) -> str | None:
            rgb = np.ascontiguousarray(crop[:, :, ::-1])
            source = rgb if wants_rgb else np.asarray(Image.fromarray(rgb).convert("L"))
            return recognizer.run_one(source).plate

        return read

    @staticmethod
    def _crop(image: np.ndarray, box: PlateBox) -> np.ndarray | None:
        height, width = image.shape[:2]
        x1, y1, x2, y2, _ = box
        pad_x, pad_y = (x2 - x1) * PLATE_PADDING, (y2 - y1) * PLATE_PADDING
        left, top = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
        right, bottom = min(width, int(x2 + pad_x)), min(height, int(y2 + pad_y))
        if right - left < 2 or bottom - top < 2:
            return None
        return image[top:bottom, left:right]

    def recognize(self, image: np.ndarray) -> PlateReading | None:
        """The best valid plate in a BGR vehicle image, or None."""
        if self._detect is None or self._read is None:
            return None
        try:
            boxes = sorted(
                (b for b in self._detect(image) if b[4] >= self.min_detection_score),
                key=lambda box: box[4],
                reverse=True,
            )
            for box in boxes:
                crop = self._crop(image, box)
                raw: Any = self._read(crop) if crop is not None else None
                plate = normalize_plate(raw) if raw else None
                if plate:
                    return PlateReading(plate, str(raw), box[4])
        except Exception:
            logger.warning("ANPR could not read an image", exc_info=True)
        return None
