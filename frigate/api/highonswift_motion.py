"""HighOnSwift camera region API: motion ROI and tracking zones.

Lets the UI (or an operator) narrow a camera's motion-detection region to a
focus_box, tune its osd_exclude_top/bottom margins, or manage its zones, and
have it apply to the running camera immediately -- no container restart.
"""

import logging
import re
from collections.abc import Callable
from typing import Any

import yaml
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from filelock import FileLock, Timeout
from pydantic import BaseModel, Field, ValidationError, field_validator

from frigate.api.auth import (
    allow_any_authenticated,
    require_camera_access,
    require_role,
)
from frigate.api.defs.tags import Tags
from frigate.config.camera.camera import CameraConfig
from frigate.config.camera.motion import validate_focus_box_value
from frigate.config.camera.updater import (
    CameraConfigUpdateEnum,
    CameraConfigUpdateTopic,
)
from frigate.config.camera.zone import ZoneConfig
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


# zones

# letters, digits, _ and -, with at least one letter. "." and all-digit names
# would be read as part of the config key path
ZONE_NAME = re.compile(r"^(?=.*[A-Za-z])[A-Za-z0-9_-]{1,64}$")
MAX_ZONES = 32
MAX_ZONE_POINTS = 64
# a polygon smaller than this share of the frame is a slip, not a zone
MIN_ZONE_AREA = 1e-4


class ZoneBody(BaseModel):
    """One zone to save. Other fields, such as the color GET returns, are ignored."""

    name: str
    points: list[tuple[float, float]] = Field(min_length=3, max_length=MAX_ZONE_POINTS)
    # empty means every tracked object
    objects: list[str] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: str) -> str:
        if not ZONE_NAME.match(v):
            raise ValueError(
                "zone names are 1-64 letters, digits, _ or -, with at least one letter"
            )
        return v

    @field_validator("points")
    @classmethod
    def _validate_points(
        cls, v: list[tuple[float, float]]
    ) -> list[tuple[float, float]]:
        # written this way round so that NaN is rejected too
        if not all(0.0 <= n <= 1.0 for point in v for n in point):
            raise ValueError("points are [x, y] pairs between 0 and 1")
        twice_area = sum(
            x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(v, v[1:] + v[:1])
        )
        if abs(twice_area) / 2 < MIN_ZONE_AREA:
            raise ValueError("the points do not enclose an area")
        return v


class ZonesUpdateBody(BaseModel):
    """All the zones a camera should have."""

    zones: list[ZoneBody] = Field(max_length=MAX_ZONES)

    @field_validator("zones")
    @classmethod
    def _validate_unique(cls, v: list[ZoneBody]) -> list[ZoneBody]:
        if len({zone.name for zone in v}) != len(v):
            raise ValueError("zone names must be unique")
        return v


async def _camera_access(camera: str, request: Request) -> None:
    """A role limited to some cameras may only reach the zones of those."""
    await require_camera_access(camera, request=request)


# any signed-in user may view, save and delete zones. auth.py exempts these
# routes from the admin-by-default check
ZONE_ACCESS = [Depends(allow_any_authenticated()), Depends(_camera_access)]


def _get_camera_config(request: Request, camera: str) -> CameraConfig:
    camera_config = request.app.frigate_config.cameras.get(camera)
    if camera_config is None:
        raise HTTPException(status_code=404, detail=f"Camera '{camera}' not found")
    return camera_config


def _zone_points(coordinates: str | list[str]) -> list[list[float]]:
    if isinstance(coordinates, str):
        values = [float(n) for n in coordinates.split(",")]
        return [values[i : i + 2] for i in range(0, len(values) - 1, 2)]
    return [[float(n) for n in point.split(",")] for point in coordinates]


def _zone_response(name: str, zone: ZoneConfig) -> dict[str, Any]:
    objects = zone.objects
    # the zone keeps its color in OpenCV's blue, green, red order
    blue, green, red = (int(n) for n in zone.color)
    return {
        "name": name,
        "points": _zone_points(zone.coordinates),
        "objects": objects.split(",") if isinstance(objects, str) else list(objects),
        "color": f"#{red:02x}{green:02x}{blue:02x}",
        "enabled": zone.enabled,
    }


def _zones_response(camera: str, camera_config: CameraConfig) -> JSONResponse:
    return JSONResponse(
        content={
            "camera": camera,
            "zones": [
                _zone_response(name, zone) for name, zone in camera_config.zones.items()
            ],
        }
    )


def _rejection(error: Exception) -> str:
    if isinstance(error, ValidationError):
        return "; ".join(problem["msg"] for problem in error.errors())
    return str(error)


def _save_zones(
    request: Request,
    camera: str,
    change: Callable[[dict[str, Any]], dict[str, Any]],
) -> None:
    """Rewrite a camera's zones in config.yml and apply them to the live camera.

    change gets the zones as the file has them and returns the new ones. The
    whole file is then validated as at startup, so that a zone Frigate would
    refuse to boot with (say one that review still requires is removed) is
    undone rather than kept.
    """
    config_file = find_config_file()
    lock = FileLock(f"{config_file}.lock", timeout=5)

    try:
        with lock:
            with open(config_file) as f:
                original = f.read()
            raw = yaml.safe_load(original) or {}
            camera_raw = (raw.get("cameras") or {}).get(camera) or {}
            zones = change(camera_raw.get("zones") or {})
            try:
                # "" removes the key altogether
                update_yaml_file_bulk(
                    config_file, {f"cameras.{camera}.zones": zones or ""}
                )
                with open(config_file) as f:
                    parsed = FrigateConfig.parse_yaml(f.read())
            except Exception as e:
                with open(config_file, "w") as f:
                    f.write(original)
                logger.warning("zones for %s were not saved: %s", camera, e)
                raise HTTPException(
                    status_code=400, detail=f"Zones not saved: {_rejection(e)}"
                ) from e
    except Timeout as e:
        raise HTTPException(
            status_code=503,
            detail="Another process is currently updating the config. Try again shortly.",
        ) from e

    # parsing gave the zones their colors and contours
    camera_config = request.app.frigate_config.cameras[camera]
    camera_config.zones = parsed.cameras[camera].zones
    request.app.config_publisher.publish_update(
        CameraConfigUpdateTopic(CameraConfigUpdateEnum.zones, camera),
        camera_config.zones,
    )


@router.get("/highonswift/zones/{camera}", dependencies=ZONE_ACCESS)
def get_zones(request: Request, camera: str):
    return _zones_response(camera, _get_camera_config(request, camera))


@router.put("/highonswift/zones/{camera}", dependencies=ZONE_ACCESS)
def put_zones(request: Request, camera: str, body: ZonesUpdateBody):
    """Replace a camera's zones. A zone kept by name keeps its other settings."""
    camera_config = _get_camera_config(request, camera)
    tracked = set(camera_config.objects.track)
    for zone in body.zones:
        unknown = sorted(set(zone.objects) - tracked)
        if unknown:
            raise HTTPException(
                status_code=400,
                detail=f"Zone '{zone.name}': {camera} does not track {', '.join(unknown)}",
            )

    def change(existing: dict[str, Any]) -> dict[str, Any]:
        zones = {}
        for zone in body.zones:
            settings = dict(existing.get(zone.name) or {})
            settings["coordinates"] = ",".join(
                str(round(n, 3)) for point in zone.points for n in point
            )
            if zone.objects:
                settings["objects"] = zone.objects
            else:
                settings.pop("objects", None)
            zones[zone.name] = settings
        return zones

    _save_zones(request, camera, change)
    return _zones_response(camera, camera_config)


@router.delete("/highonswift/zones/{camera}/{zone_name}", dependencies=ZONE_ACCESS)
def delete_zone(request: Request, camera: str, zone_name: str):
    camera_config = _get_camera_config(request, camera)

    def change(existing: dict[str, Any]) -> dict[str, Any]:
        if zone_name not in existing:
            raise HTTPException(status_code=404, detail=f"Zone '{zone_name}' not found")
        return {name: zone for name, zone in existing.items() if name != zone_name}

    _save_zones(request, camera, change)
    return _zones_response(camera, camera_config)
