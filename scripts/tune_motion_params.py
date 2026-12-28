#!/usr/bin/env python3
"""Offline grid search for ImprovedMotionDetector against YOLOX-s ground truth.

Step A runs YOLOX-s once on every 5 FPS frame of each CCTV video and marks the
frames that hold a target. Step B replays the same frames through Frigate's real
ImprovedMotionDetector for every (threshold, contour_area, frame_height) and
measures how many frames would reach YOLOX and which targets would be missed.

A frame "triggers" when the detector returns a box and is not calibrating, the
same condition frigate/video/detect.py uses to make motion regions.

Needs the Frigate image (frigate's dependencies and onnxruntime):

    docker run --rm --network none --gpus all -v "${PWD}:/workspace/frigate:ro" \
      -v "${PWD}/project-docs:/out" -w /workspace/frigate --entrypoint python3 \
      highonswift-nvr-gpu:latest scripts/tune_motion_params.py \
      --report /out/Motion_Tuning_Report.md
"""

from __future__ import annotations

import argparse
import itertools
import multiprocessing as mp
import os
import pickle
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

VIDEO_DIRS = ("test-videos", "dummy-dvr-videos")
SKIP_DIRS = {"movies"}  # feature films used to load-test the dummy DVR
NOT_CCTV = {"dummy-dvr-videos/ch1.mp4", "dummy-dvr-videos/ch2.mp4"}  # sitcom clips
SAMPLE_FPS = 5.0
MAX_DETECT_HEIGHT = 720  # config.yml detects 1080p cameras at 1280x720

TARGETS = {0: "person", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck",
           15: "cat", 16: "dog"}  # fmt: skip
TARGET_SCORE = 0.40
EVENT_GAP_SEC = 3.0
# a target box found this overlapped this long before or after has not moved
STATIC_IOU = 0.70
STATIC_OFFSETS_SEC = (-20, -10, 10, 20)

THRESHOLDS = (20, 25, 30, 35, 40, 45)
CONTOUR_AREAS = (10, 20, 35, 50, 75, 100)
FRAME_HEIGHTS = (50, 75, 100, 150)
BASELINE = (30, 10, 100)

Combo = tuple[int, int, int]  # threshold, contour_area, frame_height


# --------------------------------------------------------------------------
# videos
# --------------------------------------------------------------------------


def signature(path: Path) -> tuple[float, list[np.ndarray]]:
    """Duration and small gray frames at fixed times, to spot copies."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    frames = []
    for second in (2, 10, 20, 60, 150):
        if second >= duration:
            break
        cap.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frames.append(cv2.resize(gray, (64, 36)).astype(np.float32))
    cap.release()
    return duration, frames


def discover() -> tuple[list[Path], list[str]]:
    """Unique CCTV videos; a copy or shorter cut of another video is skipped."""
    found, notes = [], []
    for root in VIDEO_DIRS:
        for path in sorted((REPO / root).rglob("*.mp4")):
            name = path.relative_to(REPO).as_posix()
            if SKIP_DIRS & set(path.relative_to(REPO).parts):
                notes.append(f"`{name}`: feature film, not CCTV")
            elif name in NOT_CCTV:
                notes.append(f"`{name}`: sitcom clip, not CCTV")
            else:
                duration, frames = signature(path)
                found.append((duration, path, name, frames))

    kept: list[tuple[float, Path, str, list[np.ndarray]]] = []
    # longest first, so the full recording is the one kept
    for item in sorted(found, key=lambda v: (-v[0], v[2].startswith("dummy"), v[2])):
        frames = item[3]
        original = next(
            (
                k
                for k in kept
                if frames
                and len(k[3]) >= len(frames)
                and all(np.abs(a - b).mean() < 3.0 for a, b in zip(frames, k[3]))
            ),
            None,
        )
        if original:
            notes.append(f"`{item[2]}`: copy or shorter cut of `{original[2]}`")
        else:
            kept.append(item)
    return sorted(k[1] for k in kept), sorted(notes)


def sampled_frames(path: Path, limit: float | None) -> Iterator[np.ndarray]:
    """BGR frames at SAMPLE_FPS, at source resolution."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    index = taken = 0
    while cap.grab():
        if limit and index / fps >= limit:
            break
        if index / fps + 1e-6 >= taken / SAMPLE_FPS:
            ok, frame = cap.retrieve()
            if not ok:
                break
            taken += 1
            yield frame
        index += 1
    cap.release()


def detect_shape(path: Path) -> tuple[int, int]:
    """(height, width) of the detect stream Frigate would run motion on."""
    cap = cv2.VideoCapture(str(path))
    width, height = int(cap.get(3)), int(cap.get(4))
    cap.release()
    if height > MAX_DETECT_HEIGHT:
        width, height = width * MAX_DETECT_HEIGHT // height, MAX_DETECT_HEIGHT
    return height, width


def luma(frame: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """The Y plane Frigate hands the motion detector."""
    height, width = shape
    if frame.shape[:2] != shape:
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_I420)[:height]


# --------------------------------------------------------------------------
# step A: ground truth
# --------------------------------------------------------------------------


class Yolox:
    """YOLOX-s on the full frame, letterboxed to 640x640."""

    def __init__(self, model: Path) -> None:
        import onnxruntime as ort

        available = ort.get_available_providers()
        providers = [
            p
            for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
            if p in available
        ]
        self.session = ort.InferenceSession(str(model), providers=providers)
        self.provider = self.session.get_providers()[0]
        self.input = self.session.get_inputs()[0].name
        grids, strides = [], []
        for stride in (8, 16, 32):
            size = 640 // stride
            xs, ys = np.meshgrid(np.arange(size), np.arange(size))
            grids.append(np.stack((xs, ys), 2).reshape(-1, 2))
            strides.append(np.full((size * size, 1), stride))
        self.grid = np.concatenate(grids)
        self.stride = np.concatenate(strides)

    def targets(self, frame: np.ndarray) -> np.ndarray:
        """Rows of [class, score, x1, y1, x2, y2] in source pixels."""
        scale = min(640 / frame.shape[0], 640 / frame.shape[1])
        resized = cv2.resize(
            frame,
            (round(frame.shape[1] * scale), round(frame.shape[0] * scale)),
            interpolation=cv2.INTER_LINEAR,
        )
        canvas = np.full((640, 640, 3), 114, np.uint8)
        canvas[: resized.shape[0], : resized.shape[1]] = resized
        tensor = canvas.transpose(2, 0, 1)[None].astype(np.float32)
        out = self.session.run(None, {self.input: tensor})[0][0]
        scores = out[:, 4:5] * out[:, 5:]
        classes = scores.argmax(1)
        best = scores[np.arange(len(out)), classes]
        keep = (best >= TARGET_SCORE) & np.isin(classes, list(TARGETS))
        if not keep.any():
            return np.zeros((0, 6), np.float32)
        xy = (out[keep, :2] + self.grid[keep]) * self.stride[keep]
        wh = np.exp(out[keep, 2:4]) * self.stride[keep]
        boxes = np.concatenate((xy - wh / 2, wh), 1) / scale
        picked = np.array(
            cv2.dnn.NMSBoxesBatched(
                boxes.tolist(),
                best[keep].tolist(),
                classes[keep].tolist(),
                TARGET_SCORE,
                0.45,
            )
        ).reshape(-1)
        boxes = boxes[picked]
        boxes[:, 2:] += boxes[:, :2]
        return np.column_stack((classes[keep][picked], best[keep][picked], boxes))


def iou(a: np.ndarray, b: np.ndarray) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union)


def moving_flags(detections: list[np.ndarray]) -> np.ndarray:
    """True where some target was not in the same place 10 or 20 seconds away.

    10 s is Frigate's default stationary threshold. Looking that far, rather
    than at the next frames, keeps a parked vehicle whose detection flickers
    from counting as moving.
    """
    offsets = [int(s * SAMPLE_FPS) for s in STATIC_OFFSETS_SEC]
    flags = np.zeros(len(detections), bool)
    for i, boxes in enumerate(detections):
        others = [
            o
            for d in offsets
            if 0 <= i + d < len(detections)
            for o in detections[i + d]
        ]
        flags[i] = any(
            max((iou(box[2:], o[2:]) for o in others), default=0.0) < STATIC_IOU
            for box in boxes
        )
    return flags


def events_of(target: np.ndarray) -> list[tuple[int, int]]:
    """(first, last) index of each visit; visits are more than 3 s apart."""
    gap = EVENT_GAP_SEC * SAMPLE_FPS
    events: list[tuple[int, int]] = []
    for i in np.flatnonzero(target):
        if events and i - events[-1][1] - 1 <= gap:
            events[-1] = (events[-1][0], int(i))
        else:
            events.append((int(i), int(i)))
    return events


@dataclass
class Video:
    path: Path
    name: str
    shape: tuple[int, int]
    target: np.ndarray
    moving: np.ndarray
    person: np.ndarray
    person_moving: np.ndarray
    labels: dict[str, int]


def ground_truth(
    paths: list[Path], yolox: Yolox, limit: float | None, preview: Path | None
) -> list[Video]:
    videos = []
    for path in paths:
        detections, labels = [], {}
        shown = 0
        for index, frame in enumerate(sampled_frames(path, limit)):
            found = yolox.targets(frame)
            detections.append(found)
            for row in {int(c) for c in found[:, 0]}:
                labels[TARGETS[row]] = labels.get(TARGETS[row], 0) + 1
            # a few annotated frames, to check the labels by eye
            if preview and len(found) and shown < 4 and index % 101 < 5:
                for c, score, x1, y1, x2, y2 in found:
                    cv2.rectangle(
                        frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 3
                    )
                    cv2.putText(
                        frame,
                        f"{TARGETS[int(c)]} {score:.2f}",
                        (int(x1), max(int(y1) - 6, 20)),
                        0,
                        1.0,
                        (0, 0, 255),
                        2,
                    )
                cv2.imwrite(str(preview / f"{path.stem}_{index}.jpg"), frame)
                shown += 1
        target = np.array([len(d) > 0 for d in detections])
        people = [d[d[:, 0] == 0] for d in detections]  # class 0 is person
        video = Video(
            path,
            path.relative_to(REPO).as_posix(),
            detect_shape(path),
            target,
            moving_flags(detections),
            np.array([len(d) > 0 for d in people]),
            moving_flags(people),
            labels,
        )
        videos.append(video)
        print(
            f"truth {video.name}: {len(target)} frames, {int(target.sum())} with "
            f"targets ({int(video.moving.sum())} moving), {labels}",
            flush=True,
        )
    return videos


# --------------------------------------------------------------------------
# step B: replay through the real detector
# --------------------------------------------------------------------------


def make_detector(shape: tuple[int, int], combo: Combo):
    from frigate.config.config import RuntimeMotionConfig
    from frigate.motion.improved_motion import ImprovedMotionDetector

    threshold, contour_area, frame_height = combo
    config = RuntimeMotionConfig(
        frame_shape=shape,
        threshold=threshold,
        contour_area=contour_area,
        frame_height=frame_height,
    )
    return ImprovedMotionDetector(shape, config, int(SAMPLE_FPS))


def fired(detector, frame: np.ndarray) -> bool:
    return bool(detector.detect(frame)) and not detector.is_calibrating()


def replay(
    job: tuple[Path, tuple[int, int], list[Combo], float | None],
) -> tuple[Path, list[Combo], np.ndarray]:
    path, shape, combos, limit = job
    cv2.setNumThreads(1)  # as frigate/video/detect.py does
    detectors = [make_detector(shape, combo) for combo in combos]
    rows = []
    for frame in sampled_frames(path, limit):
        gray = luma(frame, shape)
        rows.append([fired(d, gray) for d in detectors])
    return path, combos, np.array(rows, bool).T


def time_detector(videos: list[Video], combos: list[Combo], limit: float) -> dict:
    """Mean detect() ms per frame, one process, on the start of every video."""
    cv2.setNumThreads(1)
    spent = dict.fromkeys(combos, 0.0)
    frames = 0
    for video in videos:
        clip = [luma(f, video.shape) for f in sampled_frames(video.path, limit)]
        for combo in combos:
            detector = make_detector(video.shape, combo)
            started = time.perf_counter()
            for gray in clip:
                detector.detect(gray)
            spent[combo] += time.perf_counter() - started
        frames += len(clip)
    return {c: spent[c] * 1000 / frames for c in combos}


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------


def pct(part: float, whole: float) -> float:
    return 100.0 * part / whole if whole else float("nan")


def metrics(videos: list[Video], triggers: dict[Path, np.ndarray]) -> dict[str, float]:
    total = sent = empty = false = target = hit = moving = moving_hit = 0
    events = caught = 0
    delays: list[int] = []
    for video in videos:
        t = triggers[video.path]
        total += len(t)
        sent += int(t.sum())
        empty += int((~video.target).sum())
        false += int((t & ~video.target).sum())
        target += int(video.target.sum())
        hit += int((t & video.target).sum())
        moving += int(video.moving.sum())
        moving_hit += int((t & video.moving).sum())
        for first, last in events_of(video.moving):
            events += 1
            at = np.flatnonzero(t[first : last + 1])
            if at.size:
                caught += 1
                delays.append(int(at[0]))
    return {
        "sent": pct(sent, total),
        "saved": 100.0 - pct(sent, total),
        "false": pct(false, empty),
        "recall": pct(hit, target),
        "moving_recall": pct(moving_hit, moving),
        "event_recall": pct(caught, events),
        "caught": caught,
        "events": events,
        "delay": float(np.mean(delays)) if delays else float("nan"),
    }


def all_visit_recall(videos: list[Video], triggers: dict[Path, np.ndarray]) -> str:
    """Visits counted over every target frame, parked vehicles included."""
    pairs = [(v, e) for v in videos for e in events_of(v.target)]
    caught = sum(bool(triggers[v.path][a : b + 1].any()) for v, (a, b) in pairs)
    return f"{caught}/{len(pairs)}"


def dominates(a: dict, b: dict) -> bool:
    keys = ("sent", "event_recall", "moving_recall", "delay")
    better = (-1, 1, 1, -1)
    x = [a[k] * s for k, s in zip(keys, better)]
    y = [b[k] * s for k, s in zip(keys, better)]
    return all(i >= j for i, j in zip(x, y)) and any(i > j for i, j in zip(x, y))


def rank(m: dict) -> tuple:
    """Fewest frames sent; within a whole percent, the one that sees more."""
    return (round(m["sent"]), -m["caught"], -m["moving_recall"], m["sent"])


def choose(
    results: dict[Combo, dict], per_video: dict[Combo, list[int]]
) -> tuple[list[Combo], list[Combo], dict[str, Combo]]:
    """The Pareto front, its top 5 and the three presets."""
    base = results[BASELINE]
    front = [
        c
        for c, m in results.items()
        if not any(dominates(o, m) for o in results.values())
    ]

    def within(recall_loss: float, event_loss: int) -> list[Combo]:
        """Cheapest first; no single video may lose more visits than allowed."""
        ok = [
            c
            for c in front
            if results[c]["moving_recall"] >= base["moving_recall"] - recall_loss
            and all(
                got >= stock - event_loss
                for got, stock in zip(per_video[c], per_video[BASELINE])
            )
        ]
        return sorted(ok, key=lambda c: rank(results[c]))

    keeps_recall = [
        c
        for c, m in results.items()
        if m["moving_recall"] >= base["moving_recall"] and m["caught"] >= base["caught"]
    ]
    balanced = within(2.0, 0)
    presets = {
        "Balanced / Default": (balanced or [BASELINE])[0],
        "Max Compute Savings (Quiet Corridor)": (within(10.0, 1) or [BASELINE])[0],
        "Max Recall (High Security)": min(
            keeps_recall,
            key=lambda c: (
                -results[c]["caught"],
                -results[c]["moving_recall"],
                results[c]["sent"],
            ),
        ),
    }
    return front, [c for c in balanced if c != BASELINE][:5], presets


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------

COLUMNS = (
    "| Setting | threshold | contour_area | frame_height | Frames Sent % | "
    "Compute Saved % | False Trigger % | Frame Recall % (all) | "
    "Frame Recall % (moving) | Event Recall % | Entry Delay | Motion ms/frame |"
)


def table_row(label: str, combo: Combo, m: dict, ms: float) -> str:
    return (
        f"| {label} | {combo[0]} | {combo[1]} | {combo[2]} | {m['sent']:.1f} | "
        f"{m['saved']:.1f} | {m['false']:.1f} | {m['recall']:.1f} | "
        f"{m['moving_recall']:.1f} | {m['event_recall']:.1f} "
        f"({m['caught']}/{m['events']}) | {m['delay']:.1f} | {ms:.2f} |"
    )


def sensitivity(results: dict[Combo, dict], axis: int, name: str) -> list[str]:
    values = sorted({c[axis] for c in results})
    lines = [
        f"### {name}",
        "",
        f"| {name} | Frames Sent % | False Trigger % | Frame Recall % (moving) | "
        "Event Recall % | Entry Delay |",
        "|---|---|---|---|---|---|",
    ]
    for value in values:
        group = [m for c, m in results.items() if c[axis] == value]
        mean = {k: np.nanmean([m[k] for m in group]) for k in group[0]}
        # the same value with the other two at their stock setting
        stock = tuple(value if i == axis else BASELINE[i] for i in range(3))
        one = results[stock]
        cells = [
            f"{mean[k]:.1f} ({one[k]:.1f})"
            for k in ("sent", "false", "moving_recall", "event_recall", "delay")
        ]
        lines.append(f"| {value} | " + " | ".join(cells) + " |")
    return lines + [""]


def summary(results: dict[Combo, dict], axis: int, name: str) -> str:
    """One sentence on what raising this parameter did, others at stock."""
    values = sorted({c[axis] for c in results})
    low, high = (
        results[tuple(v if i == axis else BASELINE[i] for i in range(3))]
        for v in (values[0], values[-1])
    )
    parts = [
        f"{label} {low[key]:.1f} to {high[key]:.1f}{unit}"
        for key, label, unit in (
            ("sent", "frames sent", "%"),
            ("false", "false triggers", "%"),
            ("moving_recall", "moving-frame recall", "%"),
            ("caught", "visits caught", f" of {low['events']}"),
        )
    ]
    return (
        f"- **Raising `{name}` from {values[0]} to {values[-1]}** (others at "
        f"stock): " + ", ".join(parts) + "."
    )


def verdict(name: str, combo: Combo, results: dict[Combo, dict]) -> str:
    m, base = results[combo], results[BASELINE]
    return (
        f"- **{name}: `threshold={combo[0]}`, `contour_area={combo[1]}`, "
        f"`frame_height={combo[2]}`.** Sends "
        f"{pct(base['sent'] - m['sent'], base['sent']):.1f}% fewer frames than "
        f"stock, visits {m['caught'] - base['caught']:+d}, moving-frame recall "
        f"{m['moving_recall'] - base['moving_recall']:+.1f} points."
    )


def build_report(
    videos: list[Video],
    notes: list[str],
    triggers: dict[Combo, dict[Path, np.ndarray]],
    results: dict[Combo, dict],
    front: list[Combo],
    presets: dict[str, Combo],
    top: list[Combo],
    ms: dict[Combo, float],
    provider: str,
) -> tuple[str, str]:
    frames = sum(len(v.target) for v in videos)
    with_target = sum(int(v.target.sum()) for v in videos)
    moving = sum(int(v.moving.sum()) for v in videos)
    table = [COLUMNS, "|" + "---|" * 12]
    table.append(table_row("Stock baseline", BASELINE, results[BASELINE], ms[BASELINE]))
    for rank, combo in enumerate(top, 1):
        table.append(table_row(f"Top {rank}", combo, results[combo], ms[combo]))

    lines = [
        "# Motion Tuning Report",
        "",
        f"Generated by `scripts/tune_motion_params.py` on "
        f"{datetime.now(UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}. YOLOX-s ran on "
        f"`{provider}`. OSD margins are the `MotionConfig` defaults "
        "(top 3%, bottom 1%); no masks or focus boxes.",
        "",
        "## Dataset Summary",
        "",
        "| Video | Motion input | 5 FPS frames | With target % | Moving target % | "
        "Visits (moving) | Labels (frames) |",
        "|---|---|---|---|---|---|---|",
    ]
    for v in videos:
        labels = ", ".join(f"{k} {n}" for k, n in sorted(v.labels.items())) or "-"
        lines.append(
            f"| `{v.name}` | {v.shape[1]}x{v.shape[0]} | {len(v.target)} | "
            f"{pct(v.target.sum(), len(v.target)):.1f} | "
            f"{pct(v.moving.sum(), len(v.target)):.1f} | "
            f"{len(events_of(v.moving))} | {labels} |"
        )
    base = triggers[BASELINE]
    lines += [
        "",
        f"**Total:** {len(videos)} videos, {frames} frames at 5 FPS. "
        f"{pct(with_target, frames):.1f}% hold a target and "
        f"{100 - pct(with_target, frames):.1f}% are empty. "
        f"{pct(moving, frames):.1f}% hold a moving target, in "
        f"{results[BASELINE]['events']} distinct visits.",
        "",
        "Skipped: " + "; ".join(notes) + ".",
        "",
        "## How to Read the Numbers",
        "",
        f"- **Target:** YOLOX-s on the full frame finds one of "
        f"{', '.join(TARGETS.values())} at score {TARGET_SCORE:.2f} or more. "
        "These are model labels, not hand labels: a missed person counts as empty "
        "and a false detection counts as a target.",
        "- **Moving target:** no box was in the same place (IoU of "
        f"{STATIC_IOU:.2f} or more) 10 or 20 seconds before or after. Motion "
        "cannot fire on a "
        "parked car, so event recall, entry delay and the ranking use moving "
        "targets. `Frame Recall % (all)` counts every target frame. Over all "
        "target frames, the baseline catches "
        f"{all_visit_recall(videos, base)} visits.",
        "- **Triggered:** motion boxes returned and the detector not calibrating. "
        "Running Frigate also sends tracked objects to YOLOX without motion, so "
        "real recall is higher and real compute savings are lower than here.",
        "- **Visit:** target frames with gaps of 3 s or less. A visit is caught if "
        "any of its frames triggers. Entry delay is in 5 FPS frames (1 = 0.2 s).",
        "",
        "## Baseline vs. Top 5 Pareto-Optimal Combos",
        "",
        f"{len(results)} combos tested; {len(front)} are Pareto-optimal on frames "
        "sent, event recall, moving-frame recall and entry delay. Top 5 are the "
        "Pareto combos that send the fewest frames while no video loses a visit "
        "against the baseline and moving-frame recall drops at most 2 points.",
        "",
        *table,
        "",
        "## Per-Parameter Sensitivity",
        "",
        summary(results, 0, "threshold"),
        summary(results, 1, "contour_area"),
        summary(results, 2, "frame_height"),
        "",
        "Each cell is the mean over all combos with that value, then in brackets "
        "the value with the other two parameters at stock.",
        "",
        *sensitivity(results, 0, "threshold"),
        *sensitivity(results, 1, "contour_area"),
        *sensitivity(results, 2, "frame_height"),
        "`contour_area` is counted in pixels of the shrunken motion frame, so the "
        "same value is a smaller part of the scene at a larger `frame_height`.",
        "",
        "## Recommended Presets",
        "",
        "Rules: **Balanced** sends the fewest frames with no video losing a "
        "visit against the baseline and at most 2 points of moving-frame recall "
        "lost. **Max Compute Savings** allows one lost visit per video and 10 "
        "points. **Max Recall** catches the most visits without going below the "
        "baseline's moving-frame recall.",
        "",
        *[verdict(n, c, results) for n, c in presets.items()],
        "",
        COLUMNS,
        "|" + "---|" * 12,
        table_row("Stock baseline", BASELINE, results[BASELINE], ms[BASELINE]),
        *[table_row(n, c, results[c], ms[c]) for n, c in presets.items()],
        "",
        "## Per-Video Check",
        "",
        "Pooled numbers can hide one bad camera. Cells are frames sent % / "
        "moving-frame recall % / visits caught.",
        "",
        "| Video | Stock baseline | " + " | ".join(presets) + " |",
        "|---" * (len(presets) + 2) + "|",
    ]
    for v in videos:
        cells = []
        for combo in (BASELINE, *presets.values()):
            m = metrics([v], triggers[combo])
            recall = (
                "-" if np.isnan(m["moving_recall"]) else f"{m['moving_recall']:.0f}"
            )
            cells.append(f"{m['sent']:.1f} / {recall} / {m['caught']}/{m['events']}")
        lines.append(f"| `{v.name}` | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Limits",
        "",
        "- The presets were picked and scored on the same footage, so expect them "
        "to do a little worse on new cameras.",
        "- No night, IR, rain or heavy foliage unless one of the videos above has it.",
        "- Frames were decoded by OpenCV and resized to the detect size, not by "
        "Frigate's ffmpeg pipeline.",
        "- Motion ms/frame was timed on this laptop, one thread; an N100 is slower.",
        "",
    ]
    return "\n".join(lines), "\n".join(table)


# --------------------------------------------------------------------------
# client report: plain frame counts
# --------------------------------------------------------------------------


def counts(videos: list[Video], triggers: dict[Path, np.ndarray]) -> dict[str, int]:
    """Frame and visit counts for one setting. "Useful" holds any target."""
    keys = (
        "frames sent useful caught missed missed_moving empty_sent "
        "person person_caught person_missed person_missed_moving "
        "visits visits_caught"
    ).split()
    c = dict.fromkeys(keys, 0)
    for v in videos:
        t = triggers[v.path]
        visits = events_of(v.target)
        for key, value in (
            ("frames", len(t)),
            ("sent", t.sum()),
            ("useful", v.target.sum()),
            ("caught", (t & v.target).sum()),
            ("missed", (~t & v.target).sum()),
            ("missed_moving", (~t & v.moving).sum()),
            ("empty_sent", (t & ~v.target).sum()),
            ("person", v.person.sum()),
            ("person_caught", (t & v.person).sum()),
            ("person_missed", (~t & v.person).sum()),
            ("person_missed_moving", (~t & v.person_moving).sum()),
            ("visits", len(visits)),
            ("visits_caught", sum(bool(t[a : b + 1].any()) for a, b in visits)),
        ):
            c[key] += int(value)
    return c


def share(part: int, whole: int) -> str:
    return f"{part:,} ({pct(part, whole):.1f}%)" if whole else "none"


def grid(header: list[str], body: list[list[str]]) -> list[str]:
    """A markdown table with the first column left, the rest right."""
    return [
        "| " + " | ".join(header) + " |",
        "|---|" + "---:|" * (len(header) - 1),
        *["| " + " | ".join(row) + " |" for row in body],
        "",
    ]


def comparison(
    videos: list[Video],
    triggers: dict[Combo, dict[Path, np.ndarray]],
    top: list[Combo],
    results: dict[Combo, dict],
    ms: dict[Combo, float],
) -> list[str]:
    """Current setting against the Top 5, as counts, then the technical details."""
    combos = [BASELINE, *top]
    names = ["Current", "Top 1 (recommended)"]
    names += [f"Top {i}" for i in range(2, len(top) + 1)]
    every = [counts(videos, triggers[c]) for c in combos]

    def row(label: str, key: str, of: str | None = None) -> list[str]:
        return [label] + [share(c[key], c[of]) if of else f"{c[key]:,}" for c in every]

    frames = [
        row("Frames sent to the AI", "sent"),
        ["Frames skipped"] + [f"{c['frames'] - c['sent']:,}" for c in every],
        row("Sent frames with nothing in them", "empty_sent"),
        row("Frames with something, picked up", "caught", "useful"),
        row("Frames with something, missed", "missed", "useful"),
        row("... of which something was moving", "missed_moving", "useful"),
        row("Frames with a person, picked up", "person_caught", "person"),
        row("Frames with a person, missed", "person_missed", "person"),
        row("... of which a person was moving", "person_missed_moving", "person"),
        ["Appearances picked up"]
        + [f"{c['visits_caught']} of {c['visits']}" for c in every],
    ]
    useful, person = every[0]["useful"], every[0]["person"]
    lines = [
        "## Top 5 Settings Compared",
        "",
        "The five settings below send the fewest frames among those that pass our "
        "quality rule (see Technical Details). Top 1 is the recommended setting.",
        "",
        f"Out of {every[0]['frames']:,} frames examined, {useful:,} had something "
        f"in them and {person:,} had a person.",
        "",
        *grid(["", *names], frames),
        "### Camera by camera: frames sent / frames missed",
        "",
    ]
    cameras = []
    for v in videos:
        each = [counts([v], triggers[c]) for c in combos]
        cameras.append(
            [f"{v.path.stem} ({each[0]['useful']:,} with something)"]
            + [f"{c['sent']:,} / {c['missed']:,}" for c in each]
        )
    lines += grid(["Recording", *names], cameras)

    def measure(label: str, key: str, form: str) -> list[str]:
        return [label] + [form.format(results[c][key]) for c in combos]

    measures = [
        measure("Frames sent", "sent", "{:.1f}%"),
        measure("Work saved", "saved", "{:.1f}%"),
        measure("Empty frames that were still sent", "false", "{:.1f}%"),
        measure("Recall, all target frames", "recall", "{:.1f}%"),
        measure("Recall, moving target frames", "moving_recall", "{:.1f}%"),
        ["Moving visits caught"]
        + [f"{results[c]['caught']} of {results[c]['events']}" for c in combos],
        measure("Mean entry delay (frames of 0.2 s)", "delay", "{:.1f}"),
        ["Motion check time per frame"] + [f"{ms[c]:.2f} ms" for c in combos],
    ]
    values = [
        [label] + [str(c[i]) for c in combos]
        for i, label in enumerate(("threshold", "contour_area", "frame_height"))
    ]
    return lines + [
        "## Technical Details",
        "",
        "### Setting values",
        "",
        *grid(["Parameter", *names], values),
        "- `threshold`: how much a pixel's brightness (0-255) must change to count.",
        "- `contour_area`: the smallest patch of changed pixels that counts as "
        "motion, measured on the shrunken motion image.",
        "- `frame_height`: the height in pixels the frame is shrunk to for the "
        "motion check.",
        "",
        "### Measured results",
        "",
        *grid(["Measure", *names], measures),
        "A *moving target* was not in the same place 10 or 20 seconds earlier or "
        "later. A *moving visit* is a run of moving target frames with gaps of "
        f"{EVENT_GAP_SEC:.0f} s or less; it is stricter than an appearance. "
        "Entry delay is how long after a visit starts the first frame is sent. "
        "Times were measured on a laptop processor, one thread; the target "
        "device will be slower. They vary with laptop load from run to run, "
        "so compare them only within this table.",
        "",
        "### How the test was run",
        "",
        f"- Detector used to label frames: YOLOX-s, full frame, score "
        f"{TARGET_SCORE:.2f} or higher.",
        "- Motion check: Frigate's `ImprovedMotionDetector` with the default "
        "on-screen-text margins, no masks or focus areas.",
        f"- {len(results)} combinations of the three parameters were tried.",
        "- Quality rule for the Top 5: no recording catches fewer moving visits "
        "than with the current setting, and moving-frame recall drops by at most "
        "2 points.",
        "",
    ]


def client_report(
    videos: list[Video],
    triggers: dict[Combo, dict[Path, np.ndarray]],
    new: Combo,
    top: list[Combo],
    results: dict[Combo, dict],
    ms: dict[Combo, float],
) -> str:
    """The same results as counts, for a reader with no technical background."""
    a, b = (counts(videos, triggers[c]) for c in (BASELINE, new))
    n = a["frames"]
    rows = [
        ("Frames examined", f"{n:,}", f"{n:,}"),
        ("**Frames sent to the AI detector**", f"{a['sent']:,}", f"{b['sent']:,}"),
        ("Frames skipped (work saved)", f"{n - a['sent']:,}", f"{n - b['sent']:,}"),
        ("Sent frames that had nothing in them", f"{a['empty_sent']:,}",
         f"{b['empty_sent']:,}"),
    ]  # fmt: skip
    useful = [
        ("Frames with something in them", f"{a['useful']:,}", f"{b['useful']:,}"),
        ("Correctly picked up by motion", share(a["caught"], a["useful"]),
         share(b["caught"], b["useful"])),
        ("**Missed**", share(a["missed"], a["useful"]),
         share(b["missed"], b["useful"])),
        ("... of which something was moving",
         share(a["missed_moving"], a["useful"]),
         share(b["missed_moving"], b["useful"])),
        ("... of which everything was staying in one place",
         share(a["missed"] - a["missed_moving"], a["useful"]),
         share(b["missed"] - b["missed_moving"], b["useful"])),
    ]  # fmt: skip
    person = [
        ("Frames with a person in them", f"{a['person']:,}", f"{b['person']:,}"),
        ("Correctly picked up by motion", share(a["person_caught"], a["person"]),
         share(b["person_caught"], b["person"])),
        ("**Missed**", share(a["person_missed"], a["person"]),
         share(b["person_missed"], b["person"])),
        ("... of which a person was moving",
         share(a["person_missed_moving"], a["person"]),
         share(b["person_missed_moving"], b["person"])),
        ("... of which people were staying in one place",
         share(a["person_missed"] - a["person_missed_moving"], a["person"]),
         share(b["person_missed"] - b["person_missed_moving"], b["person"])),
    ]  # fmt: skip

    def table(body: list[tuple[str, str, str]]) -> list[str]:
        head = ["| | Current setting | Recommended setting |", "|---|---:|---:|"]
        return head + [f"| {x} | {y} | {z} |" for x, y, z in body] + [""]

    lines = [
        "# Motion Detection Test Results",
        "",
        "## What Was Tested",
        "",
        "The camera system does not run the AI detector on every frame. A simple "
        "motion check runs first, and only frames where something moves are sent "
        "to the AI. Fewer frames sent means less load on the device. The risk is "
        "that a frame with something in it gets skipped.",
        "",
        f"We tested {len(videos)} CCTV recordings, about {n / SAMPLE_FPS / 60:.0f} "
        f"minutes in total, looking at {SAMPLE_FPS:.0f} frames every second: "
        f"**{n:,} frames**. We compared the current setting with a recommended one.",
        "",
        '"Something" means a person, car, motorcycle, bus, truck, cat or dog.',
        "",
        *grid(
            ["Setting", "threshold", "contour_area", "frame_height"],
            [
                ["Current", *map(str, BASELINE)],
                ["Recommended", *map(str, new)],
            ],
        ),
        "## Frames Sent to the AI",
        "",
        *table(rows),
        f"The recommended setting sends **{a['sent'] - b['sent']:,} fewer frames** "
        f"({pct(a['sent'] - b['sent'], a['sent']):.1f}% less work for the AI).",
        "",
        "## Was Anything Lost?",
        "",
        "### All people, vehicles and animals",
        "",
        *table(useful),
        "### People only",
        "",
        *table(person),
        "## Was Any Appearance Missed Completely?",
        "",
        "A missed frame is one fifth of a second, so a missed frame does not mean "
        "a missed person. An *appearance* is a stretch of time with something in "
        "view, ending after more than "
        f"{EVENT_GAP_SEC:.0f} seconds with nothing. It counts as picked up if at "
        "least one of its frames was sent to the AI.",
        "",
        *table(
            [
                ("Appearances", f"{a['visits']:,}", f"{b['visits']:,}"),
                (
                    "Picked up at least once",
                    f"{a['visits_caught']:,}",
                    f"{b['visits_caught']:,}",
                ),
                (
                    "**Missed completely**",
                    f"{a['visits'] - a['visits_caught']:,}",
                    f"{b['visits'] - b['visits_caught']:,}",
                ),
            ]
        ),  # fmt: skip
        "## Camera by Camera (Recommended Setting)",
        "",
        "| Recording | Frames examined | Frames sent | Frames with something | "
        "Picked up | Missed | Missed % |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for v in videos:
        c = counts([v], triggers[new])
        lines.append(
            f"| {v.path.stem} | {c['frames']:,} | {c['sent']:,} | {c['useful']:,} | "
            f"{c['caught']:,} | {c['missed']:,} | "
            f"{pct(c['missed'], c['useful']):.1f}% |"
        )
    worst = max(videos, key=lambda v: counts([v], triggers[new])["missed"])
    w = counts([worst], triggers[new])
    lines += [
        f"| **Total** | **{n:,}** | **{b['sent']:,}** | **{b['useful']:,}** | "
        f"**{b['caught']:,}** | **{b['missed']:,}** | "
        f"**{pct(b['missed'], b['useful']):.1f}%** |",
        "",
        f"**Most missed frames come from one camera, {worst.path.stem}:** "
        f"{w['missed']:,} of the {b['missed']:,}. In "
        f"{w['missed'] - w['missed_moving']:,} of them everything in view was "
        "staying in one place. On the other recordings together, "
        f"{share(b['missed'] - w['missed'], b['useful'] - w['useful'])} of the "
        "frames with something in them were missed.",
        "",
        *comparison(videos, triggers, top, results, ms),
        "## Good to Know",
        "",
        "- What is in each frame was decided by the AI detector, not checked by a "
        "person. It can overlook small or distant objects, or see one that is not "
        "there.",
        "- Motion detection cannot see something that is not moving. In live use "
        "the system also keeps following objects it has already found, which this "
        "test did not include. So it should miss less than shown here, and send "
        "somewhat more frames.",
        "- The recommended setting was chosen using these same recordings. New "
        "cameras, night time and bad weather may give different results.",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------


def run(args: argparse.Namespace):
    """Label every frame, then replay every combo. Returns what main() ranks."""
    model = args.model or next(
        p
        for p in (
            Path("/yolox-model/yolox_s.onnx"),
            REPO / "models" / "yolox_s.onnx",
        )
        if p.is_file()
    )
    if args.preview_dir:
        args.preview_dir.mkdir(parents=True, exist_ok=True)
    paths, notes = discover()
    print("videos:", [p.name for p in paths], flush=True)

    # workers start before CUDA does, and are spawned so none inherits it
    with mp.get_context("spawn").Pool(args.workers) as pool:
        yolox = Yolox(model)
        videos = ground_truth(paths, yolox, args.limit_seconds, args.preview_dir)

        combos = list(itertools.product(THRESHOLDS, CONTOUR_AREAS, FRAME_HEIGHTS))
        jobs = [
            (
                v.path,
                v.shape,
                [c for c in combos if c[0] == threshold],
                args.limit_seconds,
            )
            for v in videos
            for threshold in THRESHOLDS
        ]
        triggers: dict[Combo, dict[Path, np.ndarray]] = {c: {} for c in combos}
        for done, (path, group, fired_rows) in enumerate(
            pool.imap_unordered(replay, jobs), 1
        ):
            for combo, row in zip(group, fired_rows):
                triggers[combo][path] = row
            print(f"replay {done}/{len(jobs)}", flush=True)

    return videos, notes, triggers, yolox.provider


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--report", type=Path, default=REPO / "project-docs" / "Motion_Tuning_Report.md"
    )
    parser.add_argument("--model", type=Path, help="YOLOX-s ONNX file")
    parser.add_argument(
        "--limit-seconds", type=float, help="only the start of each video"
    )
    parser.add_argument("--preview-dir", type=Path, help="save annotated frames here")
    parser.add_argument(
        "--cache",
        type=Path,
        help="save labels and triggers here; reuse them if the file exists",
    )
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    args = parser.parse_args()

    if args.cache and args.cache.is_file():
        with args.cache.open("rb") as handle:
            videos, notes, triggers, provider = pickle.load(handle)
    else:
        videos, notes, triggers, provider = run(args)
        if args.cache:
            with args.cache.open("wb") as handle:
                pickle.dump((videos, notes, triggers, provider), handle)
    combos = list(triggers)

    results = {c: metrics(videos, triggers[c]) for c in combos}
    per_video = {
        c: [metrics([v], triggers[c])["caught"] for v in videos] for c in combos
    }
    front, top, presets = choose(results, per_video)
    timed = list(dict.fromkeys([BASELINE, *top, *presets.values()]))
    ms = time_detector(videos, timed, min(args.limit_seconds or 60.0, 60.0))

    report, table = build_report(
        videos,
        notes,
        triggers,
        results,
        front,
        presets,
        top,
        ms,
        provider,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    assert top[0] == presets["Balanced / Default"]
    technical = args.report.with_name(f"{args.report.stem}_Technical.md")
    technical.write_text(report, encoding="utf-8")
    args.report.write_text(
        client_report(
            videos, triggers, presets["Balanced / Default"], top, results, ms
        ),
        encoding="utf-8",
    )
    print(table)
    for name, combo in presets.items():
        print(f"{name}: {combo}")
    print(f"reports: {args.report}, {technical}")


if __name__ == "__main__":
    main()
