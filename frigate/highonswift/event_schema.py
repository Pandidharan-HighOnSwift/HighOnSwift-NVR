"""Edge event payload sent from the box to the cloud portal."""

import re
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any, Literal
from urllib.parse import quote

from pydantic import BaseModel, ConfigDict, Field

Priority = Literal["CRITICAL", "NORMAL"]

# zone names are matched on these words, so "intrusion_backyard",
# "Line-Crossing Gate" and "fire_zone_kitchen" are all critical
CRITICAL_ZONE_WORDS = frozenset({"intrusion", "fire", "linecrossing"})

# best shot cropped to the object, without overlays, scaled to roughly 20 KB
CROP_QUERY = "crop=1&bbox=0&timestamp=0&height=320&quality=70"

UTC_TIMESTAMP_PATTERN = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$"


class EdgeEventPayload(BaseModel):
    """A tracked object event, as reported by an edge box."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    event_id: str = Field(
        min_length=1, description="Unique across boxes: '<box_id>:<track_id>'."
    )
    site_id: str = Field(min_length=1)
    box_id: str = Field(min_length=1)
    camera_id: str = Field(min_length=1)
    track_id: str = Field(
        min_length=1,
        description="Frigate's id for the tracked object, also its event id on the box.",
    )
    label: str = Field(min_length=1)
    score: float = Field(
        ge=0, le=1, description="Highest median score of the tracked object."
    )
    priority: Priority
    zones: list[str] = Field(description="Zones entered, in order of entry.")
    timestamp_utc: str = Field(
        pattern=UTC_TIMESTAMP_PATTERN,
        description="Start of the event, ISO-8601 UTC with milliseconds and a Z.",
    )
    crop_url: str = Field(
        description="Path on the box's internal API for the best shot crop."
    )


def to_utc_timestamp(epoch_seconds: float) -> str:
    """Format a Unix timestamp as ISO-8601 UTC, such as 2026-12-07T05:34:26.123Z."""
    moment = datetime.fromtimestamp(epoch_seconds, tz=UTC)
    return moment.isoformat(timespec="milliseconds").removesuffix("+00:00") + "Z"


def is_critical_zone(zone: str) -> bool:
    """Whether a zone's name marks it as an intrusion, line crossing or fire zone."""
    words = re.findall(r"[a-z0-9]+", zone.lower())
    # "line crossing" written as two words
    pairs = {first + second for first, second in zip(words, words[1:])}
    return not CRITICAL_ZONE_WORDS.isdisjoint(set(words) | pairs)


def classify_priority(zones: Iterable[str]) -> Priority:
    return "CRITICAL" if any(is_critical_zone(zone) for zone in zones) else "NORMAL"


def build_edge_event(
    frigate_event: dict[str, Any], site_id: str, box_id: str
) -> EdgeEventPayload:
    """Build the cloud payload for a Frigate tracked object event.

    Args:
        frigate_event: A tracked object event, as published by the camera
            processor (the "after" object of a frigate/events message)
        site_id: The site the box is installed at
        box_id: The edge box
    """
    track_id = frigate_event["id"]
    # each zone once, in order of entry
    zones = list(dict.fromkeys(frigate_event.get("entered_zones") or []))

    return EdgeEventPayload(
        event_id=f"{box_id}:{track_id}",
        site_id=site_id,
        box_id=box_id,
        camera_id=frigate_event["camera"],
        track_id=track_id,
        label=frigate_event["label"],
        score=frigate_event["top_score"],
        priority=classify_priority(zones),
        zones=zones,
        timestamp_utc=to_utc_timestamp(frigate_event["start_time"]),
        crop_url=f"/api/events/{quote(track_id, safe='')}/snapshot.jpg?{CROP_QUERY}",
    )
