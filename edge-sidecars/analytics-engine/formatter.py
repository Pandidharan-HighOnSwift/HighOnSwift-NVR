"""Human-readable log lines for person and animal events.

All times are shown in the local display timezone: the TZ environment
variable, Asia/Kolkata when it is not set. Stored timestamps stay UTC.
"""

import os
from datetime import UTC, datetime, tzinfo
from zoneinfo import ZoneInfo

DEFAULT_TIMEZONE = "Asia/Kolkata"

PERSON_LABEL = "person"
ANIMAL_LABELS = frozenset(
    {
        "dog",
        "cat",
        "bird",
        "horse",
        "sheep",
        "cow",
        "bear",
        "elephant",
        "zebra",
        "giraffe",
    }
)

VEHICLE_LABELS = frozenset({"car", "motorcycle", "bus", "truck"})

CATEGORY_PERSON = "person"
CATEGORY_ANIMAL = "animal"
CATEGORY_FACE_HIDDEN = "face_hidden"
CATEGORY_VEHICLE_PLATE = "vehicle_plate"
# a person already seen on another camera
CATEGORY_CROSS_CAMERA = "cross_camera"
# an enrolled person known by their face
CATEGORY_FACE_RECOGNIZED = "face_recognized"


def get_display_tz() -> tzinfo:
    """The timezone log lines are written in."""
    return ZoneInfo(os.environ.get("TZ") or DEFAULT_TIMEZONE)


def to_utc_timestamp(epoch_seconds: float) -> str:
    """Format a Unix timestamp as ISO-8601 UTC, such as 2026-12-07T05:34:26.123Z."""
    moment = datetime.fromtimestamp(epoch_seconds, tz=UTC)
    return moment.isoformat(timespec="milliseconds").removesuffix("+00:00") + "Z"


def category_for_label(label: str) -> str | None:
    """The category, "person" or "animal", or None for labels that are not logged."""
    name = label.lower()
    if name == PERSON_LABEL:
        return CATEGORY_PERSON
    if name in ANIMAL_LABELS:
        return CATEGORY_ANIMAL
    return None


def format_time_window(
    start_epoch: float, end_epoch: float, tz: tzinfo | None = None
) -> str:
    """The window as "from <HH:MM:SS> to <HH:MM:SS> on <DD MMM YYYY>" (start date)."""
    zone = tz or get_display_tz()
    start = datetime.fromtimestamp(start_epoch, tz=zone)
    end = datetime.fromtimestamp(end_epoch, tz=zone)
    return f"from {start:%H:%M:%S} to {end:%H:%M:%S} on {_date_text(start)}"


def _date_text(moment: datetime) -> str:
    """The date as DD MMM YYYY, such as 09 Dec 2026."""
    return f"{moment.day:02d} {moment.strftime('%b')} {moment.year}"


def format_instant(epoch: float, tz: tzinfo | None = None) -> str:
    """ "at <HH:MM:SS> on <DD MMM YYYY>" for one moment in local time."""
    moment = datetime.fromtimestamp(epoch, tz=tz or get_display_tz())
    return f"at {moment:%H:%M:%S} on {_date_text(moment)}"


def format_face_hidden_message(
    camera: str, epoch: float, tz: tzinfo | None = None
) -> str:
    return f"Face hidden detected at {camera} {format_instant(epoch, tz)}"


def format_face_recognized_message(
    name: str, camera: str, epoch: float, tz: tzinfo | None = None
) -> str:
    return f"Person ({name}) recognized at {camera} {format_instant(epoch, tz)}"


def format_seen_again_message(
    person_id: str,
    camera: str,
    epoch: float,
    previous_camera: str,
    previous_epoch: float,
    tz: tzinfo | None = None,
) -> str:
    """Who is back, where they are now, and where they were before."""
    zone = tz or get_display_tz()
    now = datetime.fromtimestamp(epoch, tz=zone)
    before = datetime.fromtimestamp(previous_epoch, tz=zone)
    # the date is only repeated when it differs
    when = (
        f"at {before:%H:%M:%S}"
        if before.date() == now.date()
        else format_instant(previous_epoch, zone)
    )
    return (
        f"Person #{person_id} seen again at {camera} {format_instant(epoch, zone)}, "
        f"previously at {previous_camera} {when}"
    )


def format_vehicle_plate_message(
    plate: str, camera: str, epoch: float, tz: tzinfo | None = None
) -> str:
    return f"Vehicle No {plate} sighted at {camera} {format_instant(epoch, tz)}"


def format_person_message(
    camera: str, start_epoch: float, end_epoch: float, tz: tzinfo | None = None
) -> str:
    window = format_time_window(start_epoch, end_epoch, tz)
    return f"Person detected at {camera} {window}"


def format_animal_message(
    label: str,
    camera: str,
    start_epoch: float,
    end_epoch: float,
    tz: tzinfo | None = None,
) -> str:
    window = format_time_window(start_epoch, end_epoch, tz)
    return f"Animal ({label}) detected at {camera} {window}"


def format_event_message(
    label: str,
    camera: str,
    start_epoch: float,
    end_epoch: float,
    tz: tzinfo | None = None,
) -> str | None:
    """The log line for an event, or None when its label is not logged."""
    category = category_for_label(label)
    if category == CATEGORY_PERSON:
        return format_person_message(camera, start_epoch, end_epoch, tz)
    if category == CATEGORY_ANIMAL:
        return format_animal_message(label.lower(), camera, start_epoch, end_epoch, tz)
    return None
