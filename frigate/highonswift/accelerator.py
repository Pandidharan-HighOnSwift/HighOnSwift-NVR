"""Picks the detection hardware for the built-in YOLOX-s model.

In order of preference: a Hailo-8 NPU, then an NVIDIA GPU, then the CPU. The
ONNX detector already chooses between the GPU and the CPU, so only the Hailo-8
needs the config changed, because it runs a model compiled for it.
"""

import logging
import os
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

HAILO_DEVICE_PATH = "/dev/hailo0"
BUILTIN_MODEL_PATH = "/yolox-model/yolox_s.onnx"
HAILO_MODEL_PATH = "/config/model_cache/hailo/yolox_s_leaky.hef"

# the same model block as config/presets/hailo8-yolox.yml
HAILO_MODEL: dict[str, Any] = {
    "devices": ["hailo"],
    "model_type": "yolo-generic",
    "width": 640,
    "height": 640,
    "input_tensor": "nhwc",
    "input_pixel_format": "bgr",
    "input_dtype": "int",
    "path": HAILO_MODEL_PATH,
    "labelmap_path": "/labelmap/coco-80.txt",
}


def _uses_builtin_model(models: Any) -> bool:
    if not isinstance(models, list) or len(models) != 1:
        return False

    model = models[0]
    return (
        isinstance(model, dict)
        and model.get("devices") == ["onnx"]
        and model.get("path") == BUILTIN_MODEL_PATH
    )


def apply_accelerator(
    config: Any, exists: Callable[[str], bool] = os.path.exists
) -> Any:
    """Move the built-in model onto the Hailo-8 when this box has one.

    Only a config that runs the built-in model on ONNX is changed, so any other
    model setting stays as the owner wrote it. The config file is not touched.
    """
    if not isinstance(config, dict) or not _uses_builtin_model(config.get("models")):
        return config

    if not exists(HAILO_DEVICE_PATH):
        return config

    if not exists(HAILO_MODEL_PATH):
        logger.warning(
            "A Hailo-8 was found, but its model is missing at %s. "
            "Detection stays on the GPU or CPU.",
            HAILO_MODEL_PATH,
        )
        return config

    logger.info("Hailo-8 found, running detection on it")
    return {**config, "models": [dict(HAILO_MODEL)]}
