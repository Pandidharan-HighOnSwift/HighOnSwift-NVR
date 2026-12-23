"""HighOnSwift motion ROI API: OSD exclusion margins and focus-box control.

Lets the UI (or an operator) narrow a camera's motion-detection region to a
focus_box, or tune its osd_exclude_top/bottom margins, and have it apply to
the live motion detector immediately -- no container restart.
"""

import logging

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from filelock import FileLock, Timeout
from pydantic import BaseModel, Field, field_validator

from frigate.api.auth import allow_any_authenticated, require_role
from frigate.api.defs.tags import Tags
from frigate.config.camera.motion import validate_focus_box_value
from frigate.config.camera.updater import (
    CameraConfigUpdateEnum,
    CameraConfigUpdateTopic,
)
from frigate.config.config import FrigateConfig, RuntimeMotionConfig
from frigate.util.builtin import update_yaml_file_bulk
from frigate.util.config import find_config_file

logger = logging.getLogger(__name__)

router = APIRouter(tags=[Tags.app])


class MotionRoiUpdateBody(BaseModel):
    focus_box: list[float] | None = None
    osd_exclude_top: float | None = Field(default=None, ge=0.0, le=0.30)
    osd_exclude_bottom: float | None = Field(default=None, ge=0.0, le=0.30)

    @field_validator("focus_box")
    @classmethod
    def _validate_focus_box(cls, v: list[float] | None) -> list[float] | None:
        return validate_focus_box_value(v)


def _get_camera_motion_config(request: Request, camera: str) -> RuntimeMotionConfig:
    config: FrigateConfig = request.app.frigate_config
    camera_config = config.cameras.get(camera)
    if camera_config is None:
        raise HTTPException(status_code=404, detail=f"Camera '{camera}' not found")
    if camera_config.motion is None:
        raise HTTPException(
            status_code=404, detail=f"Camera '{camera}' has no motion config"
        )
    return camera_config.motion


def _active_area_pct(motion_config: RuntimeMotionConfig) -> float:
    mask = motion_config.rasterized_mask
    if mask is None or mask.size == 0:
        return 0.0
    return round(float((mask > 0).sum()) / float(mask.size) * 100.0, 2)


def _motion_roi_response(camera: str, motion_config: RuntimeMotionConfig) -> dict:
    return {
        "camera": camera,
        "osd_exclude_top": motion_config.osd_exclude_top,
        "osd_exclude_bottom": motion_config.osd_exclude_bottom,
        "focus_box": motion_config.focus_box,
        "active_area_pct": _active_area_pct(motion_config),
    }


def _persist_and_publish(
    request: Request, camera: str, motion_config: RuntimeMotionConfig
) -> None:
    """Write the new values to config.yml and publish the live update.

    Publishing to the existing motion CameraConfigUpdateTopic is what makes
    the running camera process call update_mask() on its
    ImprovedMotionDetector -- the same mechanism /config/set already uses
    for in-memory motion updates (see frigate/api/app.py).
    """
    config_file = find_config_file()
    lock = FileLock(f"{config_file}.lock", timeout=5)
    updates = {
        f"cameras.{camera}.motion.osd_exclude_top": motion_config.osd_exclude_top,
        f"cameras.{camera}.motion.osd_exclude_bottom": motion_config.osd_exclude_bottom,
        f"cameras.{camera}.motion.focus_box": (
            motion_config.focus_box if motion_config.focus_box is not None else ""
        ),
    }

    try:
        with lock:
            update_yaml_file_bulk(config_file, updates)
    except Timeout as e:
        raise HTTPException(
            status_code=503,
            detail="Another process is currently updating the config. Try again shortly.",
        ) from e

    request.app.config_publisher.publish_update(
        CameraConfigUpdateTopic(CameraConfigUpdateEnum.motion, camera),
        motion_config,
    )


@router.get(
    "/highonswift/motion-roi/{camera}",
    dependencies=[Depends(allow_any_authenticated())],
)
def get_motion_roi(request: Request, camera: str):
    motion_config = _get_camera_motion_config(request, camera)
    return JSONResponse(content=_motion_roi_response(camera, motion_config))


@router.put(
    "/highonswift/motion-roi/{camera}",
    dependencies=[Depends(require_role(["admin"]))],
)
def put_motion_roi(request: Request, camera: str, body: MotionRoiUpdateBody):
    camera_config = request.app.frigate_config.cameras.get(camera)
    motion_config = _get_camera_motion_config(request, camera)

    updates = body.model_dump(exclude_unset=True)
    if not updates:
        raise HTTPException(status_code=400, detail="No fields to update")

    if "focus_box" in updates:
        motion_config.focus_box = updates["focus_box"]
    if "osd_exclude_top" in updates:
        motion_config.osd_exclude_top = updates["osd_exclude_top"]
    if "osd_exclude_bottom" in updates:
        motion_config.osd_exclude_bottom = updates["osd_exclude_bottom"]

    motion_config.rebuild_rasterized_mask(camera_config.frame_shape)
    _persist_and_publish(request, camera, motion_config)

    return JSONResponse(content=_motion_roi_response(camera, motion_config))


@router.delete(
    "/highonswift/motion-roi/{camera}",
    dependencies=[Depends(require_role(["admin"]))],
)
def delete_motion_roi(request: Request, camera: str):
    camera_config = request.app.frigate_config.cameras.get(camera)
    motion_config = _get_camera_motion_config(request, camera)

    motion_config.focus_box = None
    motion_config.rebuild_rasterized_mask(camera_config.frame_shape)
    _persist_and_publish(request, camera, motion_config)

    return JSONResponse(content=_motion_roi_response(camera, motion_config))
