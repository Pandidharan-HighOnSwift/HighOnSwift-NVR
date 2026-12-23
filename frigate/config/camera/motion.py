from typing import Any

from pydantic import Field, field_serializer, field_validator

from ..base import FrigateBaseModel
from .mask import MotionMaskConfig

__all__ = ["MotionConfig", "validate_focus_box_value", "FOCUS_BOX_MIN_SIZE"]

# Minimum normalized width/height a focus_box must span -- guards against a
# near-zero-area box that would starve the detector of any usable frame.
FOCUS_BOX_MIN_SIZE = 0.05


def validate_focus_box_value(v: list[float] | None) -> list[float] | None:
    """Shared focus_box validation, also used by the motion-roi API router."""
    if v is None:
        return v
    if len(v) != 4:
        raise ValueError("focus_box must have exactly 4 values: [x1, y1, x2, y2]")
    x1, y1, x2, y2 = v
    if not (0.0 <= x1 < x2 <= 1.0):
        raise ValueError("focus_box requires 0.0 <= x1 < x2 <= 1.0")
    if not (0.0 <= y1 < y2 <= 1.0):
        raise ValueError("focus_box requires 0.0 <= y1 < y2 <= 1.0")
    if (x2 - x1) < FOCUS_BOX_MIN_SIZE or (y2 - y1) < FOCUS_BOX_MIN_SIZE:
        raise ValueError(f"focus_box must be at least {FOCUS_BOX_MIN_SIZE} wide and tall")
    return v


class MotionConfig(FrigateBaseModel):
    enabled: bool = Field(
        default=True,
        title="Enable motion detection",
        description="Enable or disable motion detection for all cameras; can be overridden per-camera.",
    )
    threshold: int = Field(
        default=30,
        title="Motion threshold",
        description="Pixel difference threshold used by the motion detector; higher values reduce sensitivity (range 1-255).",
        ge=1,
        le=255,
    )
    lightning_threshold: float = Field(
        default=0.8,
        title="Lightning threshold",
        description="Threshold to detect and ignore brief lighting spikes (lower is more sensitive, values between 0.3 and 1.0). This does not prevent motion detection entirely; it merely causes the detector to stop analyzing additional frames once the threshold is exceeded. Motion-based recordings are still created during these events.",
        ge=0.3,
        le=1.0,
    )
    skip_motion_threshold: float | None = Field(
        default=None,
        title="Skip motion threshold",
        description="If set to a value between 0.0 and 1.0, and more than this fraction of the image changes in a single frame, the detector will return no motion boxes and immediately recalibrate. This can save CPU and reduce false positives during lightning, storms, etc., but may miss real events such as a PTZ camera auto‑tracking an object. The trade‑off is between dropping a few megabytes of recordings versus reviewing a couple short clips. Leave unset (None) to disable this feature.",
        ge=0.0,
        le=1.0,
    )
    improve_contrast: bool = Field(
        default=True,
        title="Improve contrast",
        description="Apply contrast improvement to frames before motion analysis to help detection.",
    )
    contour_area: int | None = Field(
        default=10,
        title="Contour area",
        description="Minimum contour area in pixels required for a motion contour to be counted.",
    )
    delta_alpha: float = Field(
        default=0.2,
        title="Delta alpha",
        description="Alpha blending factor used in frame differencing for motion calculation.",
    )
    frame_alpha: float = Field(
        default=0.01,
        title="Frame alpha",
        description="Alpha value used when blending frames for motion preprocessing.",
    )
    frame_height: int | None = Field(
        default=100,
        title="Frame height",
        description="Height in pixels to scale frames to when computing motion.",
    )
    mask: dict[str, MotionMaskConfig | None] = Field(
        default_factory=dict,
        title="Mask coordinates",
        description="Ordered x,y coordinates defining the motion mask polygon used to include/exclude areas.",
    )
    mqtt_off_delay: int = Field(
        default=30,
        title="MQTT off delay",
        description="Seconds to wait after last motion before publishing an MQTT 'off' state.",
    )
    enabled_in_config: bool | None = Field(
        default=None,
        title="Original motion state",
        description="Indicates whether motion detection was enabled in the original static configuration.",
    )
    raw_mask: dict[str, MotionMaskConfig | None] = Field(
        default_factory=dict, exclude=True
    )
    osd_exclude_top: float = Field(
        default=0.03,
        title="OSD exclude top",
        description="Fraction of frame height to exclude from motion detection at the top edge, to mask a burned-in OSD/timestamp overlay. Calibrated default from scripts/calibrate_osd_margins.py.",
        ge=0.0,
        le=0.30,
    )
    osd_exclude_bottom: float = Field(
        default=0.01,
        title="OSD exclude bottom",
        description="Fraction of frame height to exclude from motion detection at the bottom edge, to mask a burned-in OSD/timestamp overlay. Calibrated default from scripts/calibrate_osd_margins.py.",
        ge=0.0,
        le=0.30,
    )
    focus_box: list[float] | None = Field(
        default=None,
        title="Focus box",
        description="Normalized [x1, y1, x2, y2] inclusion box. When set, motion detection is restricted to this region only and osd_exclude_top/osd_exclude_bottom are not applied (the box itself is expected to exclude any OSD area).",
    )

    @field_validator("focus_box")
    @classmethod
    def _validate_focus_box(cls, v: list[float] | None) -> list[float] | None:
        return validate_focus_box_value(v)

    @field_serializer("mask", when_used="json")
    def serialize_mask(self, value: Any, info):
        if self.raw_mask:
            return self.raw_mask
        return value

    @field_serializer("raw_mask", when_used="json")
    def serialize_raw_mask(self, value: Any, info):
        return None
