#!/usr/bin/env python3
"""Compare other motion detectors with Frigate's on one CCTV video.

Labels, moving/static split, appearances, visits and OSD margins all come from
scripts/tune_motion_params.py, so the counts match the motion tuning report.
Every method is grid-searched and scored on the same 5 FPS frames.

Needs the Frigate image (frigate's dependencies, onnxruntime and PyAV):

    docker run --rm --network none --gpus all -v "${PWD}:/workspace/frigate:ro" \
      -v "${PWD}/project-docs:/out" -w /workspace/frigate --entrypoint python3 \
      highonswift-nvr-gpu:latest scripts/benchmark_motion_methods.py \
      --report /out/Motion_Methods_Comparison_HallSeg.md
"""

from __future__ import annotations

import argparse
import itertools
import multiprocessing as mp
import os
import pickle
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import tune_motion_params as tune  # noqa: E402

VIDEO = tune.REPO / "test-videos" / "HallSeg.mp4"
CURRENT = tune.BASELINE  # threshold, contour_area, frame_height
RECOMMENDED = (40, 20, 100)
SIMILAR = 0.15  # CPU time within this share of the recommended setting
TIMING_FRAMES = 300

FRIGATE = "Frigate motion"
ABSDIFF = "Frame difference"
SSIM = "SSIM"
MOG2 = "MOG2"
KNN = "KNN"
FLOW = "Optical flow"
CODEC = "Codec motion vectors"
METHODS = (ABSDIFF, SSIM, MOG2, KNN, FLOW, CODEC)

# For each method: the parameters that change the image work ("heavy"), then the
# ones that only change the yes/no decision made from it ("light").
HEAVY: dict[str, dict[str, tuple]] = {
    ABSDIFF: {"frame_height": (50, 100, 150), "blur_ksize": (3, 5, 9)},
    SSIM: {"frame_height": (50, 100, 150), "win_size": (5, 7, 11)},
    MOG2: {
        "frame_height": (50, 100, 150),
        "history": (100, 250, 500),
        "varThreshold": (16, 25, 40, 60),
        "detectShadows": (True, False),
    },
    KNN: {
        "frame_height": (50, 100, 150),
        "history": (100, 250, 500),
        "dist2Threshold": (200, 400, 600, 1000),
        "detectShadows": (True, False),
    },
    FLOW: {"frame_height": (50, 75, 100), "winsize": (9, 15, 21)},
    CODEC: {},
}
LIGHT: dict[str, dict[str, tuple]] = {
    ABSDIFF: {
        "threshold": (15, 20, 25, 30, 35, 40, 45),
        "contour_area": (10, 20, 35, 50, 75),
    },
    SSIM: {
        "ssim_diff_thresh": (0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25),
        "min_area": (10, 20, 35, 50),
    },
    MOG2: {"contour_area": (10, 20, 35, 50, 75)},
    KNN: {"contour_area": (10, 20, 35, 50, 75)},
    FLOW: {
        "mag_threshold": (0.5, 1.0, 1.5, 2.0, 3.0),
        "min_moving_pct": (0.002, 0.005, 0.01, 0.02, 0.04),
    },
    CODEC: {
        "mv_mag_threshold": (1.0, 2.0, 3.0, 5.0, 8.0),
        "min_mv_blocks": (3, 5, 10, 20, 40),
        "min_block_pct": (0.002, 0.005, 0.01, 0.02),
    },
}

Key = tuple[str, tuple, tuple]  # method, heavy values, light values
SHAPE: tuple[int, int] = (0, 0)  # detect (height, width), set in every process


# --------------------------------------------------------------------------
# the methods: each returns step(gray) -> one row of measurements per frame
# --------------------------------------------------------------------------


def motion_size(height: int) -> tuple[int, int]:
    """(width, height) of the shrunken frame, as ImprovedMotionDetector does."""
    return height * SHAPE[1] // SHAPE[0], height


def excluded(height: int) -> np.ndarray:
    """Pixels inside the default OSD margins, at the shrunken size."""
    from frigate.config.config import RuntimeMotionConfig

    config = RuntimeMotionConfig(frame_shape=SHAPE, frame_height=height)
    return (
        cv2.resize(
            config.rasterized_mask, motion_size(height), interpolation=cv2.INTER_AREA
        )
        == 0
    )


def shrink(gray: np.ndarray, height: int, mask: np.ndarray) -> np.ndarray:
    small = cv2.resize(gray, motion_size(height), interpolation=cv2.INTER_NEAREST)
    small[mask] = 0
    return small


def largest_area(binary: np.ndarray, mask: np.ndarray) -> float:
    """Area of the biggest changed patch, after one dilation as Frigate does."""
    binary[mask] = 0
    found = cv2.findContours(
        cv2.dilate(binary, None, iterations=1),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )[-2]
    return max((cv2.contourArea(c) for c in found), default=0.0)


def absdiff_step(frame_height: int, blur_ksize: int, thresholds: tuple) -> Callable:
    mask = excluded(frame_height)
    previous = None

    def step(gray: np.ndarray) -> list[float]:
        nonlocal previous
        small = shrink(gray, frame_height, mask)
        small = cv2.GaussianBlur(small, (blur_ksize, blur_ksize), 0)
        if previous is None:
            previous = small
            return [0.0] * len(thresholds)
        delta = cv2.absdiff(small, previous)
        previous = small
        return [
            largest_area(cv2.threshold(delta, t, 255, cv2.THRESH_BINARY)[1], mask)
            for t in thresholds
        ]

    return step


def ssim_step(frame_height: int, win_size: int, thresholds: tuple) -> Callable:
    """Structural similarity with the previous frame, in plain OpenCV."""
    mask = excluded(frame_height)
    window = (win_size, win_size)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    previous = None

    def mean(image: np.ndarray) -> np.ndarray:
        return cv2.boxFilter(image, cv2.CV_32F, window)

    def step(gray: np.ndarray) -> list[float]:
        nonlocal previous
        x = shrink(gray, frame_height, mask).astype(np.float32)
        mx = mean(x)
        vx = mean(x * x) - mx * mx
        if previous is None:
            previous = x, mx, vx
            return [0.0] * len(thresholds)
        y, my, vy = previous
        previous = x, mx, vx
        covariance = mean(x * y) - mx * my
        ssim = ((2 * mx * my + c1) * (2 * covariance + c2)) / (
            (mx * mx + my * my + c1) * (vx + vy + c2)
        )
        difference = 1.0 - ssim
        return [
            largest_area((difference > t).astype(np.uint8) * 255, mask)
            for t in thresholds
        ]

    return step


def subtractor_step(model, frame_height: int, shadows: bool) -> Callable:
    mask = excluded(frame_height)

    def step(gray: np.ndarray) -> list[float]:
        foreground = model.apply(shrink(gray, frame_height, mask))
        if shadows:  # shadow pixels are 127; only real foreground counts
            foreground = cv2.threshold(foreground, 200, 255, cv2.THRESH_BINARY)[1]
        return [largest_area(foreground, mask)]

    return step


def flow_step(frame_height: int, winsize: int, thresholds: tuple) -> Callable:
    mask = excluded(frame_height)
    usable = int((~mask).sum())
    previous = None

    def step(gray: np.ndarray) -> list[float]:
        nonlocal previous
        small = shrink(gray, frame_height, mask)
        if previous is None:
            previous = small
            return [0.0] * len(thresholds)
        flow = cv2.calcOpticalFlowFarneback(
            previous, small, None, 0.5, 3, winsize, 3, 5, 1.2, 0
        )
        previous = small
        magnitude = cv2.magnitude(flow[..., 0], flow[..., 1])
        magnitude[mask] = 0
        return [np.count_nonzero(magnitude > t) / usable for t in thresholds]

    return step


def make_step(method: str, heavy: tuple, thresholds: tuple) -> Callable:
    if method == ABSDIFF:
        return absdiff_step(*heavy, thresholds)
    if method == SSIM:
        return ssim_step(*heavy, thresholds)
    if method == FLOW:
        return flow_step(*heavy, thresholds)
    height, history, limit, shadows = heavy
    create = (
        cv2.createBackgroundSubtractorMOG2
        if method == MOG2
        else cv2.createBackgroundSubtractorKNN
    )
    return subtractor_step(create(history, limit, shadows), height, shadows)


def thresholds_of(method: str) -> tuple:
    """The light values that change the measurement itself."""
    name = {
        ABSDIFF: "threshold",
        SSIM: "ssim_diff_thresh",
        FLOW: "mag_threshold",
    }.get(method)
    return LIGHT[method][name] if name else (None,)


def decide(method: str, measured: np.ndarray, light: tuple) -> np.ndarray:
    """Frames x bool for one light combination."""
    if method in (ABSDIFF, SSIM):
        threshold, area = light
        return measured[:, thresholds_of(method).index(threshold)] > area
    if method == FLOW:
        magnitude, share = light
        return measured[:, thresholds_of(method).index(magnitude)] >= share
    return measured[:, 0] > light[0]


def init_worker(shape: tuple[int, int], frames_file: str) -> None:
    global SHAPE, FRAMES
    SHAPE = shape
    FRAMES = np.load(frames_file, mmap_mode="r")
    cv2.setNumThreads(1)


def measure(job: tuple[str, tuple]) -> tuple[str, tuple, np.ndarray]:
    method, heavy = job
    step = make_step(method, heavy, thresholds_of(method))
    return method, heavy, np.array([step(np.array(g)) for g in FRAMES])


# --------------------------------------------------------------------------
# codec motion vectors
# --------------------------------------------------------------------------


def decode(path: Path, export: bool):
    """Frames from a single-threaded software decode, with or without vectors."""
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        if export:
            stream.codec_context.options = {"flags2": "+export_mvs"}
        yield from container.decode(stream)


def block_stats(frame, magnitudes: tuple) -> list[tuple[int, float]]:
    """(moving blocks, share of picture they cover) for every magnitude."""
    data = frame.side_data.get("MOTION_VECTORS")
    if data is None:  # key frame: the codec stores no motion
        return [(0, 0.0)] * len(magnitudes)
    v = data.to_ndarray()
    top = 0.03 * frame.height
    bottom = frame.height * 0.99
    v = v[(v["dst_y"] >= top) & (v["dst_y"] <= bottom)]
    length = np.hypot(v["motion_x"], v["motion_y"]) / np.maximum(v["motion_scale"], 1)
    stats = []
    for magnitude in magnitudes:
        moving = v[length >= magnitude]
        # a block with two references has two vectors; count it once
        place = moving["dst_x"].astype(np.int64) * 100000 + moving["dst_y"]
        _, first = np.unique(place, return_index=True)
        area = (moving["w"][first].astype(float) * moving["h"][first]).sum()
        stats.append((len(first), area / (frame.width * (bottom - top))))
    return stats


def codec_windows(path: Path, fps: float) -> list[list]:
    """For each 5 FPS sample, the stats of every frame since the sample before."""
    magnitudes = LIGHT[CODEC]["mv_mag_threshold"]
    windows, pending = [], []
    taken = 0
    for index, frame in enumerate(decode(path, True)):
        pending.append(block_stats(frame, magnitudes))
        if index / fps + 1e-6 >= taken / tune.SAMPLE_FPS:
            windows.append(pending)
            pending, taken = [], taken + 1
    return windows


def codec_decide(windows: list[list], light: tuple) -> np.ndarray:
    magnitude, blocks, share = light
    i = LIGHT[CODEC]["mv_mag_threshold"].index(magnitude)
    return np.array(
        [any(f[i][0] >= blocks and f[i][1] >= share for f in w) for w in windows]
    )


def codec_cost(path: Path, samples: int) -> tuple[float, float]:
    """(ms to read the vectors, extra decode ms to export them) per 5 FPS frame."""
    magnitudes = LIGHT[CODEC]["mv_mag_threshold"][:1]
    plain, exported, reading = [], [], []
    for _ in range(3):
        for export, spent in ((False, plain), (True, exported)):
            started = time.perf_counter()
            for _ in decode(path, export):
                pass
            spent.append(time.perf_counter() - started)
        total = 0.0
        for frame in decode(path, True):
            started = time.perf_counter()
            block_stats(frame, magnitudes)
            total += time.perf_counter() - started
        reading.append(total)
    extra = max(float(np.median(exported) - np.median(plain)), 0.0)
    return float(np.median(reading)) * 1000 / samples, extra * 1000 / samples


def codec_name(path: Path) -> str:
    try:
        import av

        with av.open(str(path)) as container:
            return container.streams.video[0].codec_context.name
    except Exception:
        return "unknown"


# --------------------------------------------------------------------------
# timing
# --------------------------------------------------------------------------


def time_step(step: Callable, frames: np.ndarray) -> float:
    started = time.perf_counter()
    for gray in frames:
        step(gray)
    return (time.perf_counter() - started) * 1000 / len(frames)


def step_for(key: Key) -> Callable:
    """A fresh detector doing exactly the work one combination needs."""
    method, heavy, light = key
    if method == FRIGATE:
        detector = tune.make_detector(SHAPE, light)
        return detector.detect
    threshold = (light[0],) if method in (ABSDIFF, SSIM, FLOW) else (None,)
    return make_step(method, heavy, threshold)


def precise_times(keys: list[Key], frames: np.ndarray) -> dict[Key, float]:
    """Median of 3 full passes, taking turns so load affects all alike."""
    spent: dict[Key, list[float]] = {k: [] for k in keys}
    for _ in range(3):
        for key in keys:
            spent[key].append(time_step(step_for(key), frames))
    return {k: float(np.median(v)) for k, v in spent.items()}


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------


def run(model: Path, workers: int) -> dict:
    global SHAPE
    print("labelling", VIDEO.name, flush=True)
    with tempfile.TemporaryDirectory() as scratch:
        SHAPE = tune.detect_shape(VIDEO)
        frames = np.stack(
            [tune.luma(f, SHAPE) for f in tune.sampled_frames(VIDEO, None)]
        )
        frames_file = str(Path(scratch) / "frames.npy")
        np.save(frames_file, frames)

        combos = list(
            itertools.product(tune.THRESHOLDS, tune.CONTOUR_AREAS, tune.FRAME_HEIGHTS)
        )
        jobs = [
            (method, heavy)
            for method, grid in HEAVY.items()
            if method != CODEC
            for heavy in itertools.product(*grid.values())
        ]
        triggers: dict[Key, np.ndarray] = {}
        context = mp.get_context("spawn")
        with context.Pool(workers, init_worker, (SHAPE, frames_file)) as pool:
            video = tune.ground_truth([VIDEO], tune.Yolox(model), None, None)[0]
            assert len(video.target) == len(frames)

            replays = [
                (VIDEO, SHAPE, [c for c in combos if c[0] == t], None)
                for t in tune.THRESHOLDS
            ]
            for _, group, rows in pool.imap_unordered(tune.replay, replays):
                for combo, row in zip(group, rows):
                    triggers[FRIGATE, (), combo] = row
            print("Frigate grid done", flush=True)

            for done, (method, heavy, values) in enumerate(
                pool.imap_unordered(measure, jobs), 1
            ):
                for light in itertools.product(*LIGHT[method].values()):
                    triggers[method, heavy, light] = decide(method, values, light)
                if done % 20 == 0 or done == len(jobs):
                    print(f"measured {done}/{len(jobs)}", flush=True)

        codec_note, codec_ms = "", (0.0, 0.0)
        try:
            fps = cv2.VideoCapture(str(VIDEO)).get(cv2.CAP_PROP_FPS)
            windows = codec_windows(VIDEO, fps)
            if not any(n for w in windows for f in w for n, _ in f):
                raise RuntimeError("the decoder returned no motion vectors")
            assert len(windows) == len(frames), (len(windows), len(frames))
            for light in itertools.product(*LIGHT[CODEC].values()):
                triggers[CODEC, (), light] = codec_decide(windows, light)
            codec_ms = codec_cost(VIDEO, len(frames))
            print("codec vectors done", flush=True)
        except Exception as error:  # report it as unavailable, never fake it
            codec_note = f"{type(error).__name__}: {error}"
            print("codec vectors unavailable:", codec_note, flush=True)

        # rough time of every heavy configuration, on the first minute
        cv2.setNumThreads(1)
        clip = frames[:TIMING_FRAMES]
        rough: dict[tuple[str, tuple], float] = {}
        for method, heavy in jobs:
            light = tuple(v[len(v) // 2] for v in LIGHT[method].values())
            rough[method, heavy] = time_step(step_for((method, heavy, light)), clip)
        for height in tune.FRAME_HEIGHTS:
            key = (FRIGATE, (), (CURRENT[0], CURRENT[1], height))
            rough[FRIGATE, height] = time_step(step_for(key), clip)
        print("timing sweep done", flush=True)

    return {
        "video": video,
        "shape": SHAPE,
        "triggers": triggers,
        "rough": rough,
        "codec_note": codec_note,
        "codec_ms": codec_ms,
        "codec_name": codec_name(VIDEO),
    }


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------


def score(video: tune.Video, fired: np.ndarray) -> dict:
    by_path = {video.path: fired}
    counted = tune.counts([video], by_path)
    measured = tune.metrics([video], by_path)
    return counted | {
        "recall": measured["recall"],
        "moving_recall": measured["moving_recall"],
        "moving_visits": measured["events"],
        "moving_caught": measured["caught"],
        "delay": measured["delay"],
    }


def qualifies(m: dict, current: dict, recommended: dict) -> bool:
    return (
        m["visits_caught"] == m["visits"]
        and m["moving_caught"] >= recommended["moving_caught"]
        and m["moving_recall"] >= current["moving_recall"] - 2.0
    )


def rank(m: dict) -> tuple:
    """Fewest frames sent; within a whole percent, the one that sees more."""
    return (
        round(100 * m["sent"] / m["frames"]),
        -m["moving_caught"],
        -m["moving_recall"],
        m["sent"],
    )


def pareto_top(keys: list[Key], scores: dict, count: int = 3) -> list[Key]:
    """Best distinct results that no other result beats on every measure."""

    def point(k: Key) -> tuple:
        m = scores[k]
        return (-m["sent"], m["moving_caught"], m["moving_recall"], -m["delay"])

    distinct: dict[tuple, Key] = {}
    for key in keys:
        distinct.setdefault(point(key), key)
    front = [
        k
        for p, k in distinct.items()
        if not any(o != p and all(a >= b for a, b in zip(o, p)) for o in distinct)
    ]
    return sorted(front, key=lambda k: rank(scores[k]))[:count]


def rough_time(data: dict, key: Key) -> float:
    method, heavy, light = key
    if method == CODEC:
        return sum(data["codec_ms"])
    return data["rough"][method, light[2] if method == FRIGATE else heavy]


def speed(ms: float, reference: float) -> str:
    if ms < reference * (1 - SIMILAR):
        return "Faster"
    return "Similar" if ms <= reference * (1 + SIMILAR) else "Slower"


def safe(m: dict, reference: dict) -> bool:
    """Misses no more movement than the reference, and no appearance or visit."""
    return (
        m["visits_caught"] == m["visits"]
        and m["moving_caught"] >= reference["moving_caught"]
        and m["missed_moving"] <= reference["missed_moving"]
    )


def fewest(keys: list[Key], scores: dict) -> Key:
    return min(
        keys,
        key=lambda k: (
            scores[k]["sent"],
            scores[k]["missed_moving"],
            scores[k]["missed"],
        ),
    )


def half_counts(data: dict, key: Key, second: bool) -> tuple[int, int]:
    """(frames sent, frames with something missed) on one half of the video."""
    target = data["video"].target
    middle = len(target) // 2
    cut = slice(middle, None) if second else slice(None, middle)
    fired = data["triggers"][key][cut]
    return int(fired.sum()), int((~fired & target[cut]).sum())


def halves(data: dict, keys: list[Key], same_safety: bool) -> list[tuple]:
    """Choose on the first half of the video, then score the unseen second half."""
    video = data["video"]
    middle = len(video.target) // 2

    def part(cut: slice) -> tune.Video:
        fields = ("target", "moving", "person", "person_moving")
        return replace(video, **{f: getattr(video, f)[cut] for f in fields})

    first, second = part(slice(None, middle)), part(slice(middle, None))
    a, b = (("Frigate motion", (), c) for c in (CURRENT, RECOMMENDED))
    base = {k: score(first, data["triggers"][k][:middle]) for k in (a, b)}
    rows = []
    for method in (FRIGATE, *METHODS):
        mine = {
            k: score(first, data["triggers"][k][:middle])
            for k in keys
            if k[0] == method
        }
        if same_safety:
            fit = [k for k, m in mine.items() if safe(m, base[b])]
        else:
            fit = [k for k, m in mine.items() if qualifies(m, base[a], base[b])]
        if not fit:
            continue
        chosen = (
            fewest(fit, mine) if same_safety else min(fit, key=lambda k: rank(mine[k]))
        )
        rows.append((method, chosen, score(second, data["triggers"][chosen][middle:])))
    for name, key in (("Current setting", a), ("Recommended setting", b)):
        rows.append((name, key, score(second, data["triggers"][key][middle:])))
    return rows


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------


def settings(key: Key) -> str:
    method, heavy, light = key
    if method == FRIGATE:
        names = ("threshold", "contour_area", "frame_height")
        return ", ".join(f"{n}={v}" for n, v in zip(names, light))
    values = dict(zip(HEAVY[method], heavy)) | dict(zip(LIGHT[method], light))
    return ", ".join(f"{n}={v}" for n, v in values.items())


def build_report(data: dict) -> tuple[str, str]:
    video, triggers = data["video"], data["triggers"]
    scores = {k: score(video, fired) for k, fired in triggers.items()}
    a_key = (FRIGATE, (), CURRENT)
    b_key = (FRIGATE, (), RECOMMENDED)
    a, b = scores[a_key], scores[b_key]

    fit = {
        method: [k for k, m in scores.items() if k[0] == method and qualifies(m, a, b)]
        for method in (FRIGATE, *METHODS)
    }
    best = {m: min(k, key=lambda x: rank(scores[x])) for m, k in fit.items() if k}
    top = {m: pareto_top(fit[m], scores) for m in fit}

    # best that also fits the CPU budget, judged by the rough timing sweep
    budget = rough_time(data, b_key) * (1 + SIMILAR)
    cheap = {}
    for method, keys in fit.items():
        inside = [k for k in keys if rough_time(data, k) <= budget]
        if inside:
            cheap[method] = min(inside, key=lambda x: rank(scores[x]))

    matched = {}
    for method in (FRIGATE, *METHODS):
        keys = [
            k
            for k, m in scores.items()
            if k[0] == method and safe(m, b) and rough_time(data, k) <= budget
        ]
        if keys:
            matched[method] = fewest(keys, scores)
    lossless = [
        k
        for k, m in scores.items()
        if safe(m, b)
        and m["missed"] <= b["missed"]
        and m["sent"] < b["sent"]
        and rough_time(data, k) <= budget
    ]

    frames = np.stack(
        [tune.luma(f, data["shape"]) for f in tune.sampled_frames(VIDEO, None)]
    )
    shortlist = [a_key, b_key, *best.values(), *cheap.values(), *matched.values()]
    shortlist += [k for keys in top.values() for k in keys]
    timed = list(dict.fromkeys(k for k in shortlist if k[0] != CODEC))
    cv2.setNumThreads(1)
    ms = precise_times(timed, frames)
    ms |= {k: sum(data["codec_ms"]) for k in shortlist if k[0] == CODEC}

    columns = [("Current setting", a_key), ("Recommended setting", b_key)]
    columns += [(m, best[m]) for m in METHODS if m in best]
    total = a["frames"]

    def grid(header: list[str], body: list[list[str]]) -> list[str]:
        return tune.grid(header, body)

    def row(label: str, value: Callable[[Key], str]) -> list[str]:
        return [label] + [value(k) for _, k in columns]

    def count(name: str) -> Callable[[Key], str]:
        return lambda k: f"{scores[k][name]:,}"

    def part(name: str, of: str) -> Callable[[Key], str]:
        return lambda k: tune.share(scores[k][name], scores[k][of])

    def still(name: str, moving: str, of: str) -> Callable[[Key], str]:
        return lambda k: tune.share(scores[k][name] - scores[k][moving], scores[k][of])

    def verdict(k: Key) -> str:
        if k == b_key:
            return "(reference)"
        return speed(ms[k], ms[b_key])

    header = ["", *[n for n, _ in columns]]
    main = [
        row("Frames examined", count("frames")),
        row("**Frames sent to the AI**", count("sent")),
        row(
            "Frames skipped (work saved)",
            lambda k: tune.share(total - scores[k]["sent"], total),
        ),
        row("Sent frames with nothing in them", count("empty_sent")),
        row("Frames with something, picked up", part("caught", "useful")),
        row("Frames with something, missed", part("missed", "useful")),
        row("... something was moving", part("missed_moving", "useful")),
        row(
            "... everything staying in one place",
            still("missed", "missed_moving", "useful"),
        ),
        row(
            "Appearances picked up",
            lambda k: f"{scores[k]['visits_caught']} of {scores[k]['visits']}",
        ),
        row("Motion check time per frame", lambda k: f"{ms[k]:.2f} ms"),
        row("**Speed against recommended**", verdict),
    ]

    people = [
        row("Frames with a person", count("person")),
        row("Picked up", part("person_caught", "person")),
        row("Missed", part("person_missed", "person")),
        row("... a person was moving", part("person_missed_moving", "person")),
        row(
            "... people staying in one place",
            still("person_missed", "person_missed_moving", "person"),
        ),
    ]
    everything = [
        row("Frames with something", count("useful")),
        row("Picked up", part("caught", "useful")),
        row("Missed", part("missed", "useful")),
        row("... something was moving", part("missed_moving", "useful")),
        row(
            "... everything staying in one place",
            still("missed", "missed_moving", "useful"),
        ),
    ]
    appearances = [
        row("Appearances", count("visits")),
        row("Picked up at least once", count("visits_caught")),
        row(
            "**Missed completely**",
            lambda k: str(scores[k]["visits"] - scores[k]["visits_caught"]),
        ),
    ]

    unseen = {name: m for name, _, m in halves(data, list(scores), True)}
    others = [m["missed_moving"] for name, m in unseen.items() if name in METHODS]
    saving = {
        m: k
        for m, k in matched.items()
        if m in METHODS and scores[k]["sent"] < b["sent"]
    }
    b_first = half_counts(data, b_key, False)
    b_second = half_counts(data, b_key, True)
    if lossless:
        k = fewest(lossless, scores)
        gain = b["sent"] - scores[k]["sent"]
        worse = sum(half_counts(data, x, True)[1] > b_second[1] for x in lossless)
        answer = (
            "**Recommendation: keep our recommended setting.** "
            f"{len(lossless)} settings ({', '.join(sorted({x[0] for x in lossless}))})"
            " did send fewer frames without missing more over the whole video, but "
            f"the gain is small: at most {gain:,} frames "
            f"({tune.pct(gain, b['sent']):.1f}%). They were found by trying many "
            f"settings on this same video, and on its second half {worse} of the "
            f"{len(lossless)} missed more frames than the recommended setting."
        )
        # the fair test: choose without seeing the second half
        for method in sorted({x[0] for x in lossless}):
            early = []
            for x in scores:
                if x[0] != method or rough_time(data, x) > budget:
                    continue
                sent, missed = half_counts(data, x, False)
                if sent < b_first[0] and missed <= b_first[1]:
                    early.append(x)
            if early:
                chosen = min(early, key=lambda x: half_counts(data, x, False))
                sent, missed = half_counts(data, chosen, True)
                answer += (
                    f" A {method} setting chosen this way on the first half only "
                    f"sent {sent:,} frames on the second half and missed "
                    f"{missed:,}, against {b_second[0]:,} sent and {b_second[1]:,} "
                    "missed for the recommended setting."
                )
    else:
        answer = (
            "**Recommendation: keep our recommended setting.** No method, at any "
            "setting with a similar or lower processing time, sent fewer frames "
            "without missing more frames that had something in them."
        )
    if saving:
        k = fewest(list(saving.values()), scores)
        m = scores[k]
        answer += (
            "\n\nIf only *movement* matters, some methods do save more on this "
            f"video ({', '.join(saving)}). The biggest saving is {k[0]}: "
            f"{m['sent']:,} frames sent against {b['sent']:,}, with "
            f"{m['missed_moving']:,} moving frames missed against "
            f"{b['missed_moving']:,}. The price is that it misses {m['missed']:,} "
            f"frames with something in them, against {b['missed']:,}, mostly "
            "people who have stopped moving."
        )
    if others:
        answer += (
            "\n\nWe also chose each method's setting on the first half of the "
            "video and tested it on the second half. There the other methods "
            f"missed {min(others)} to {max(others)} frames with movement, and the "
            "recommended setting missed "
            f"{unseen['Recommended setting']['missed_moving']}."
        )
    absent = [m for m in METHODS if m not in best]

    like_columns = [("Recommended setting", b_key)]
    like_columns += [
        ("Frigate, tuned here" if m == FRIGATE else m, matched.get(m))
        for m in (FRIGATE, *METHODS)
    ]
    like_header = ["", *[n for n, _ in like_columns]]

    def like_row(label: str, value: Callable[[Key], str]) -> list[str]:
        return [label] + [value(k) if k else "-" for _, k in like_columns]

    like = [
        like_row("**Frames sent to the AI**", count("sent")),
        like_row("Moving frames missed", count("missed_moving")),
        like_row(
            "Still-in-one-place frames missed",
            lambda k: f"{scores[k]['missed'] - scores[k]['missed_moving']:,}",
        ),
        like_row(
            "Appearances picked up",
            lambda k: f"{scores[k]['visits_caught']} of {scores[k]['visits']}",
        ),
        like_row("Motion check time per frame", lambda k: f"{ms[k]:.2f} ms"),
    ]

    lines = [
        "# Motion Detection Methods Compared: HallSeg",
        "",
        "## What Was Tested",
        "",
        "The camera system runs a simple motion check first, and sends only frames "
        "with movement to the AI. We tested whether another kind of motion check "
        "does this better than the one we use now.",
        "",
        f"One CCTV recording (HallSeg), about {total / tune.SAMPLE_FPS / 60:.0f} "
        f"minutes, at {tune.SAMPLE_FPS:.0f} frames every second: "
        f"**{total:,} frames**. {a['useful']:,} of them had something in them.",
        "",
        '"Something" means a person, car, motorcycle, bus, truck, cat or dog.',
        "",
        answer,
        "",
        "## Same Safety on Movement: Who Saves More?",
        "",
        "Each method's most saving setting that misses no more moving frames than "
        "the recommended setting, in a similar or lower time. A dash means the "
        "method has no such setting.",
        "",
        *grid(like_header, like),
        "## Best of Each Method Compared",
        "",
        "Each new method was tried with many settings, and only its best one is "
        "shown. *Faster / Similar / Slower* compares processing time with the "
        f"recommended setting (within {SIMILAR:.0%} counts as similar).",
        "",
        *grid(header, main),
    ]
    if absent:
        lines += [
            "No setting of these methods passed our quality rule, so they are not "
            "shown: " + ", ".join(absent) + ".",
            "",
        ]
    if CODEC in best:
        lines += [
            "Codec motion vectors come from the video decoder. They are not "
            "available when the video is decoded by the graphics chip, as it "
            "normally is on the target device.",
            "",
        ]
    lines += [
        "## Was Anything Lost?",
        "",
        "### All people, vehicles and animals",
        "",
        *grid(header, everything),
        "### People only",
        "",
        *grid(header, people),
        "## Was Any Appearance Missed Completely?",
        "",
        "An *appearance* is a stretch of time with something in view, ending after "
        f"more than {tune.EVENT_GAP_SEC:.0f} seconds with nothing. It counts as "
        "picked up if at least one of its frames was sent to the AI.",
        "",
        *grid(header, appearances),
        "## Technical Details",
        "",
        f"Generated by `scripts/benchmark_motion_methods.py` on "
        f"{datetime.now(UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}. Video codec: "
        f"`{data['codec_name']}`, motion input {data['shape'][1]}x{data['shape'][0]}.",
        "",
        "### Quality rule",
        "",
        "A combination qualifies if it picks up every appearance, catches at least "
        f"as many moving visits as the recommended setting ({b['moving_caught']} of "
        f"{b['moving_visits']}), and its moving-frame recall is no more than 2 "
        "points below the current setting's "
        f"({a['moving_recall']:.1f}%). The best one sends the fewest frames; within "
        "a whole percent, more moving visits and higher moving recall decide. To "
        "*beat* the recommended setting it must also send fewer frames, miss no "
        f"more moving frames, and take at most {SIMILAR:.0%} longer.",
        "",
        "### Winning settings",
        "",
    ]
    tried = {m: sum(k[0] == m for k in scores) for m in (FRIGATE, *METHODS)}
    lines += grid(
        ["Method", "Combinations tried", "Qualified", "Best setting"],
        [
            [
                m,
                f"{tried[m]:,}",
                f"{len(fit[m]):,}",
                f"`{settings(best[m])}`" if m in best else "none qualified",
            ]
            for m in (FRIGATE, *METHODS)
        ],
    )
    lines += [
        "`Frigate motion` here is our current detector tuned on this one video. It "
        "is a fair yardstick for the other methods, which were also tuned on it.",
        "",
        "### Top 3 per method",
        "",
        "Pareto results (frames sent, moving visits, moving recall, entry delay) "
        "among qualifying combinations. Entry delay is in 5 FPS frames.",
        "",
    ]

    def detail(label: str, k: Key) -> list[str]:
        m = scores[k]
        return [
            label,
            f"`{settings(k)}`",
            f"{m['sent']:,}",
            f"{m['empty_sent']:,}",
            f"{m['recall']:.1f}%",
            f"{m['moving_recall']:.1f}%",
            f"{m['moving_caught']} of {m['moving_visits']}",
            f"{m['delay']:.1f}",
            f"{ms[k]:.2f}",
            "yes" if ms[k] <= ms[b_key] else "no",
        ]

    def unseen_table(rows: list[tuple]) -> list[str]:
        head = ["Method", "Sent", "Moving frames missed", "Moving visits"]
        return grid(
            [*head, "Appearances"],
            [
                [
                    name,
                    f"{m['sent']:,} of {m['frames']:,}",
                    f"{m['missed_moving']:,}",
                    f"{m['moving_caught']} of {m['moving_visits']}",
                    f"{m['visits_caught']} of {m['visits']}",
                ]
                for name, _, m in rows
            ],
        )

    detail_header = [
        "Result",
        "Setting",
        "Sent",
        "Empty sent",
        "Recall (all)",
        "Recall (moving)",
        "Moving visits",
        "Delay",
        "ms/frame",
        "CPU <= recommended",
    ]
    ranked = [detail("Current", a_key), detail("Recommended", b_key)]
    for method in (FRIGATE, *METHODS):
        ranked += [detail(f"{method} #{i}", k) for i, k in enumerate(top[method], 1)]
    lines += grid(detail_header, ranked)
    lines += [
        "### Settings that sent fewer and missed no more (whole video)",
        "",
        *grid(
            [
                "Setting",
                "Sent",
                "Missed",
                "First half sent / missed",
                "Second half sent / missed",
            ],
            [
                [
                    f"{k[0]}: `{settings(k)}`",
                    f"{scores[k]['sent']:,}",
                    f"{scores[k]['missed']:,}",
                    " / ".join(f"{n:,}" for n in half_counts(data, k, False)),
                    " / ".join(f"{n:,}" for n in half_counts(data, k, True)),
                ]
                for k in [b_key, *sorted(lossless, key=lambda x: scores[x]["sent"])]
            ],
        ),
        "### Settings in the same-safety table",
        "",
        *grid(detail_header, [detail(m, k) for m, k in matched.items()]),
        "### Best within the recommended setting's CPU time",
        "",
        "Chosen using a timing pass on the first minute, then timed again in full.",
        "",
        *grid(
            detail_header,
            [detail(m, cheap[m]) for m in (FRIGATE, *METHODS) if m in cheap],
        ),
        "### Picked on the first half, scored on the second",
        "",
        "Each method's setting is chosen on the first half of the video only, then "
        "scored on footage it was not chosen on.",
        "",
        "Chosen by the quality rule:",
        "",
        *unseen_table(halves(data, list(scores), False)),
        "Chosen as in the same-safety table (no more moving frames missed):",
        "",
        *unseen_table(halves(data, list(scores), True)),
        "### How each method decides",
        "",
        "- All methods shrink the grayscale frame with nearest-neighbour resizing "
        "and ignore the top 3% and bottom 1% (the default on-screen-text margins).",
        "- Frame difference: Gaussian blur, difference from the previous 5 FPS "
        "frame, threshold, one dilation, largest patch over `contour_area`.",
        "- SSIM: plain OpenCV box-filter SSIM against the previous frame "
        "(`skimage` is not installed). Pixels with `1 - SSIM` over the threshold, "
        "one dilation, largest patch over `min_area`.",
        "- MOG2 / KNN: OpenCV background subtractor, shadows dropped, one "
        "dilation, largest patch over `contour_area`. No blur.",
        "- Optical flow: Farneback between 5 FPS frames; the share of pixels "
        "moving more than `mag_threshold` must reach `min_moving_pct`.",
        "- Frigate motion: `ImprovedMotionDetector`, including its start-up "
        "calibration and contrast stretch. The other methods have neither.",
        "",
        "### How codec motion vectors were extracted",
        "",
    ]
    if data["codec_note"]:
        lines += [f"**Unavailable:** {data['codec_note']}", ""]
    else:
        read, extra = data["codec_ms"]
        lines += [
            "PyAV, single thread, decoder option `flags2=+export_mvs`; vectors read "
            "from each frame's `MOTION_VECTORS` side data. Every source frame since "
            "the previous 5 FPS sample is checked, and one passing frame sends the "
            "sample. Key frames carry no vectors. Cost per 5 FPS frame: "
            f"{read:.2f} ms to read them plus {extra:.2f} ms of extra decode time. "
            "Decoding itself is not counted for any method.",
            "",
        ]
    lines += [
        "### Limits",
        "",
        "- `HallSeg.mp4` only: one indoor camera, one scene, one lens and codec "
        "setting. No outdoor, night/IR, rain or foliage conditions were isolated.",
        f"- Only {a['visits']} appearances and {a['moving_visits']} moving visits, "
        "so these two measures barely separate the methods.",
        "- Hundreds of settings were tried per method and the best reported, on the "
        "footage used to score it. The two Frigate baselines were not tuned on it.",
        "- Times are from a laptop processor, one thread, and vary with load. The "
        "target device (N100) will be slower.",
        "- Codec vectors depend on how the camera encodes video.",
        "",
        "## Good to Know",
        "",
        "- What is in each frame was decided by the AI detector, not checked by a "
        "person. It can overlook small or distant objects, or see one that is not "
        "there.",
        "- Motion detection cannot see something that is not moving. In live use the "
        "system also keeps following objects it has already found, which this test "
        "did not include.",
        "- One recording is not enough to change the system. A method that does "
        "well here needs testing on other cameras, at night and in bad weather.",
        "",
    ]
    console = "\n".join([answer, "", *grid(header, main)])
    return "\n".join(lines), console


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--report",
        type=Path,
        default=tune.REPO / "project-docs" / "Motion_Methods_Comparison_HallSeg.md",
    )
    parser.add_argument("--model", type=Path, default=Path("/yolox-model/yolox_s.onnx"))
    parser.add_argument(
        "--cache",
        type=Path,
        help="save the grid results here; reuse them if the file exists",
    )
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    args = parser.parse_args()

    global SHAPE
    if args.cache and args.cache.is_file():
        with args.cache.open("rb") as handle:
            data = pickle.load(handle)
    else:
        data = run(args.model, args.workers)
        if args.cache:
            with args.cache.open("wb") as handle:
                pickle.dump(data, handle)
    SHAPE = data["shape"]

    report, console = build_report(data)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding="utf-8")
    print(console)
    print(f"report: {args.report}")


if __name__ == "__main__":
    main()
