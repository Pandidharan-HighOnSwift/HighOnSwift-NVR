#!/usr/bin/env python3
"""Calibrate OSD/timestamp exclusion margins for ImprovedMotionDetector.

Samples frames ~1 second apart from the local CCTV test footage, measures
row-wise pixel-change energy in the top/bottom edge bands of each frame
(where DVR/camera on-screen-display timestamps usually sit), and reports the
smallest top/bottom exclusion percentage at which that persistent OSD
activity disappears on every video -- so a default `osd_exclude_top` /
`osd_exclude_bottom` can be picked from data instead of guessing.

Standalone by design: it does not import frigate.* or modify any source
file. It re-implements, at the level of comments pointing back at the real
code, the slice of ImprovedMotionDetector's pipeline that matters for this
measurement (frame_height-based resize -- see
frigate/motion/improved_motion.py and frigate/config/camera/motion.py) so it
can run outside the frigate package/Docker image with just opencv + numpy.

Usage:
    python scripts/calibrate_osd_margins.py
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRATCH_DIR = REPO_ROOT / "scratch"

VIDEO_SOURCE_DIRS = ["test-videos", "dummy-dvr-videos"]
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".flv", ".wmv", ".ts", ".m4v"}
# Not real CCTV footage (bulk movie files used for unrelated testing) -- skip.
SKIP_DIR_NAMES = {"movies"}
# Visually confirmed to be sitcom clips used as dummy filler (not CCTV footage),
# despite living alongside real camera captures -- skip explicitly so they don't
# masquerade as "no OSD" real footage in the report. Update this set if the
# dummy-footage inventory changes.
NON_CCTV_FILES = {
    "test-videos/PF.mp4",
    "dummy-dvr-videos/ch1.mp4",
    "dummy-dvr-videos/ch2.mp4",
}

# Matches MotionConfig.frame_height default (frigate/config/camera/motion.py).
FRAME_HEIGHT = 100
# Matches MotionConfig.threshold default -- the real detector's per-pixel
# difference cutoff (frigate/config/camera/motion.py).
PIXEL_DIFF_THRESHOLD = 30
MAX_SAMPLES = 60
MIN_SAMPLES = 10
SAMPLE_INTERVAL_SEC = 1.0
CANDIDATE_PCTS = [0, 2, 4, 6, 8, 10, 12, 15]
SAFETY_BUFFER_PCT = 1
DUP_CHECK_BYTES = 1 << 20  # 1 MiB prefix compare for duplicate detection
# A row counts as "edge-active" (likely OSD/vignette, not ambient scene noise)
# once its activation frequency clears the interior baseline by this margin.
# Capped below 1.0 (see detect_osd_extent) so a video with an already-high
# baseline doesn't get an unreachable cutoff. 0.3 was chosen by sweeping
# 0.2-0.4 against the known-ticking cam1_person clock and the clean-looking
# cam2_person/HallWide clips: the detected extent was stable across that
# whole range, so 0.3 sits in the middle of it rather than at an edge case.
PROMINENCE_MARGIN = 0.3
# Interior rows this active most of the time mean the scene itself (foliage,
# foot traffic, etc.) is noisy enough that edge-band attribution is unreliable.
AMBIENT_HIGH_THRESHOLD = 0.6
EDGE_GAP_TOLERANCE = 2  # quiet rows allowed before extent-from-edge stops


@dataclass
class VideoResult:
    rel_path: str
    width: int
    height: int
    fps: float
    n_samples: int
    top_osd_pct: float
    bottom_osd_pct: float
    ambient_baseline: float
    triggers: dict[int, bool]  # candidate pct -> still triggers (top or bottom)
    recommended_top_pct: int
    recommended_bottom_pct: int
    preview_path: Path


def discover_videos(repo_root: Path) -> tuple[list[Path], list[str]]:
    """Walk the CCTV test-footage roots, skipping non-video and non-CCTV files.

    Dedup is checked against every video seen so far -- including ones
    already skipped as non-CCTV/bulk filler -- so a byte-identical copy of a
    skipped file (e.g. a sitcom clip re-saved under a DVR channel name)
    doesn't slip through and get analyzed as if it were real footage.
    """
    seen_by_size: dict[int, Path] = {}
    videos: list[Path] = []
    notes: list[str] = []

    for root_name in VIDEO_SOURCE_DIRS:
        root = repo_root / root_name
        if not root.is_dir():
            notes.append(f"skip (directory not found): {root_name}/")
            continue

        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
                continue

            rel_to_repo = path.relative_to(repo_root).as_posix()
            rel_parts = path.relative_to(root).parts[:-1]

            size = path.stat().st_size
            dup_of = seen_by_size.get(size)
            if dup_of is not None and _same_prefix(path, dup_of):
                notes.append(
                    f"skip (duplicate of {dup_of.relative_to(repo_root).as_posix()}): "
                    f"{rel_to_repo}"
                )
                continue
            seen_by_size[size] = path

            if any(part.lower() in SKIP_DIR_NAMES for part in rel_parts):
                notes.append(f"skip (not CCTV footage, bulk movie filler): {rel_to_repo}")
                continue
            if rel_to_repo in NON_CCTV_FILES:
                notes.append(
                    f"skip (visually confirmed non-CCTV sitcom clip, dummy filler): {rel_to_repo}"
                )
                continue

            videos.append(path)

    return videos, notes


def _same_prefix(a: Path, b: Path, nbytes: int = DUP_CHECK_BYTES) -> bool:
    with open(a, "rb") as fa, open(b, "rb") as fb:
        return fa.read(nbytes) == fb.read(nbytes)


def sample_gray_frames(
    path: Path,
) -> tuple[list[np.ndarray], int, int, float] | None:
    """Grab grayscale frames ~1s apart, up to MAX_SAMPLES."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_sec = frame_count / fps if fps > 0 else 0.0

    n_samples = min(MAX_SAMPLES, max(MIN_SAMPLES, int(duration_sec / SAMPLE_INTERVAL_SEC)))

    frames: list[np.ndarray] = []
    for i in range(n_samples):
        target_frame = int(i * SAMPLE_INTERVAL_SEC * fps)
        if target_frame >= frame_count > 0:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ok, frame = cap.read()
        if not ok:
            continue
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))

    cap.release()
    if len(frames) < 2:
        return None
    return frames, width, height, fps


def resize_to_motion_frame(gray: np.ndarray, orig_width: int, orig_height: int) -> np.ndarray:
    """Same resize ImprovedMotionDetector.__init__ computes (frame_height=100)."""
    motion_width = FRAME_HEIGHT * orig_width // orig_height
    return cv2.resize(gray, (motion_width, FRAME_HEIGHT), interpolation=cv2.INTER_NEAREST)


def row_activation_profile(frames_resized: list[np.ndarray]) -> np.ndarray:
    """Per-row fraction of sampled 1s-apart pairs with a real pixel change.

    Using each row's peak |diff| (not the row mean) avoids diluting a thin
    strip of ticking timestamp digits, static-logo edges, or a fisheye
    vignette border against the rest of a wide frame -- any of those read as
    "persistent edge-band activity" that osd_exclude_top/bottom is meant to
    mask out. A plain mean would wash out a 20px-tall clock in a 1920px-wide
    row almost entirely.
    """
    row_active = [
        (cv2.absdiff(a, b).astype(np.float32).max(axis=1) > PIXEL_DIFF_THRESHOLD)
        for a, b in zip(frames_resized, frames_resized[1:])
    ]
    return np.stack(row_active, axis=0).mean(axis=0)  # shape: (FRAME_HEIGHT,)


def detect_osd_extent(row_activation: np.ndarray) -> tuple[float, float, float]:
    """Return (top_pct, bottom_pct, ambient_baseline) of edge-band activity.

    Rows are 1:1 with percent since FRAME_HEIGHT == 100. `ambient_baseline`
    is the interior (middle 60%) rows' own activation rate -- real scene
    motion (foot traffic, swaying foliage) raises it, and it is reported so
    a video where it's already high can be flagged as unreliable for
    attributing edge activity specifically to an OSD/vignette rather than to
    the scene itself. An edge row counts as "edge-active" once it clears
    that baseline by PROMINENCE_MARGIN, capped so a high-baseline (ambient-
    noisy) scene still gets a reachable cutoff instead of silently always
    reporting 0% -- the ambient-flag/caveat is what communicates that this
    case is lower-confidence, not an inflated cutoff.
    """
    top_band = row_activation[: int(FRAME_HEIGHT * 0.20)]
    bottom_band = row_activation[int(FRAME_HEIGHT * 0.80) :]
    mid_band = row_activation[int(FRAME_HEIGHT * 0.20) : int(FRAME_HEIGHT * 0.80)]

    baseline = float(np.median(mid_band)) if mid_band.size else 0.0
    spike_level = min(baseline + PROMINENCE_MARGIN, 0.97)

    def extent_from_edge(band: np.ndarray, from_start: bool) -> int:
        rows = band if from_start else band[::-1]
        count = 0
        gap = 0
        for v in rows:
            if v >= spike_level:
                count += gap + 1
                gap = 0
            else:
                gap += 1
                if gap > EDGE_GAP_TOLERANCE:
                    break
        return count

    top_pct = extent_from_edge(top_band, from_start=True)
    bottom_pct = extent_from_edge(bottom_band, from_start=False)
    return float(top_pct), float(bottom_pct), baseline


def triggers_at_candidates(top_pct: float, bottom_pct: float) -> dict[int, bool]:
    return {pct: (top_pct > pct or bottom_pct > pct) for pct in CANDIDATE_PCTS}


def recommended_pct(detected_pct: float) -> int:
    for pct in CANDIDATE_PCTS:
        if pct >= detected_pct:
            return pct
    return CANDIDATE_PCTS[-1]


def save_preview(
    path: Path,
    sample_frame_bgr: np.ndarray,
    recommended_top_pct: int,
    recommended_bottom_pct: int,
) -> None:
    SCRATCH_DIR.mkdir(exist_ok=True)
    preview = sample_frame_bgr.copy()
    height = preview.shape[0]
    top_y = int(height * recommended_top_pct / 100)
    bottom_y = int(height * (100 - recommended_bottom_pct) / 100)

    cv2.line(preview, (0, top_y), (preview.shape[1], top_y), (0, 0, 255), 2)
    cv2.line(preview, (0, bottom_y), (preview.shape[1], bottom_y), (0, 0, 255), 2)
    cv2.putText(
        preview,
        f"osd_exclude_top={recommended_top_pct}%",
        (8, max(top_y + 20, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 255),
        2,
    )
    cv2.putText(
        preview,
        f"osd_exclude_bottom={recommended_bottom_pct}%",
        (8, min(bottom_y - 10, preview.shape[0] - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 255),
        2,
    )
    cv2.imwrite(str(path), preview)


def analyze_video(path: Path, repo_root: Path) -> VideoResult | None:
    sampled = sample_gray_frames(path)
    if sampled is None:
        return None
    frames, width, height, fps = sampled

    resized = [resize_to_motion_frame(f, width, height) for f in frames]
    row_activation = row_activation_profile(resized)
    top_pct, bottom_pct, ambient_baseline = detect_osd_extent(row_activation)

    rec_top = min(CANDIDATE_PCTS[-1], recommended_pct(top_pct) + SAFETY_BUFFER_PCT)
    rec_bottom = min(CANDIDATE_PCTS[-1], recommended_pct(bottom_pct) + SAFETY_BUFFER_PCT)

    preview_path = SCRATCH_DIR / f"osd_margin_preview_{path.stem}.png"
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(len(frames) // 2 * SAMPLE_INTERVAL_SEC * fps))
    ok, sample_bgr = cap.read()
    cap.release()
    if ok:
        save_preview(preview_path, sample_bgr, rec_top, rec_bottom)

    return VideoResult(
        rel_path=str(path.relative_to(repo_root)),
        width=width,
        height=height,
        fps=fps,
        n_samples=len(frames),
        top_osd_pct=top_pct,
        bottom_osd_pct=bottom_pct,
        ambient_baseline=ambient_baseline,
        triggers=triggers_at_candidates(top_pct, bottom_pct),
        recommended_top_pct=rec_top,
        recommended_bottom_pct=rec_bottom,
        preview_path=preview_path,
    )


def print_report(results: list[VideoResult], notes: list[str]) -> None:
    if notes:
        print("Skipped files:")
        for note in notes:
            print(f"  - {note}")
        print()

    header = (
        f"{'Video':32} {'Resolution':11} {'OSD top':9} {'OSD bottom':11} {'Ambient':8}"
        + " ".join(f"{p:>4}%" for p in CANDIDATE_PCTS)
        + f"  {'Rec. top':9} {'Rec. bottom':11}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        trig_cells = " ".join(
            f"{'Y' if r.triggers[p] else 'N':>5}" for p in CANDIDATE_PCTS
        )
        noisy = "*" if r.ambient_baseline > AMBIENT_HIGH_THRESHOLD else " "
        print(
            f"{r.rel_path:32} {f'{r.width}x{r.height}':11} "
            f"{f'{r.top_osd_pct:.0f}%':9} {f'{r.bottom_osd_pct:.0f}%':11} "
            f"{r.ambient_baseline:.2f}{noisy}  "
            f"{trig_cells}  {f'{r.recommended_top_pct}%':9} {f'{r.recommended_bottom_pct}%':11}"
        )
    print()
    print(
        "Ambient* flags a video whose interior (middle 60% of rows) is already "
        f"active in >{AMBIENT_HIGH_THRESHOLD:.0%} of samples (e.g. swaying foliage, "
        "constant foot traffic) -- its edge-band % is less reliably attributable "
        "to OSD/vignette alone; verify its preview PNG before trusting that row."
    )
    print()

    if not results:
        print("No videos analyzed -- nothing to recommend.")
        return

    clean = [r for r in results if r.ambient_baseline <= AMBIENT_HIGH_THRESHOLD]
    noisy_results = [r for r in results if r.ambient_baseline > AMBIENT_HIGH_THRESHOLD]
    basis = clean or results
    overall_top = max(r.recommended_top_pct for r in basis)
    overall_bottom = max(r.recommended_bottom_pct for r in basis)
    print(
        "Recommended defaults "
        f"({'covers every clean-scene video below' if clean else 'covers every video analyzed'}, "
        "~1% safety buffer included):"
    )
    print(f"  osd_exclude_top    = {overall_top}%")
    print(f"  osd_exclude_bottom = {overall_bottom}%")
    if noisy_results:
        print(
            "  (excluded from this basis -- ambient-noisy scene, check manually: "
            + ", ".join(r.rel_path for r in noisy_results)
            + ")"
        )
    print()
    print("Per-video preview PNGs (gitignored, scratch/ directory):")
    for r in results:
        print(f"  - {r.rel_path} -> {r.preview_path.relative_to(REPO_ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repo root containing test-videos/ and dummy-dvr-videos/ (default: project root).",
    )
    args = parser.parse_args()

    videos, notes = discover_videos(args.repo_root)
    if not videos:
        print("No CCTV video files found under test-videos/ or dummy-dvr-videos/.")
        print_report([], notes)
        return

    results: list[VideoResult] = []
    for path in videos:
        print(f"Analyzing {path.relative_to(args.repo_root)} ...")
        result = analyze_video(path, args.repo_root)
        if result is None:
            notes.append(f"skip (could not read frames): {path.relative_to(args.repo_root)}")
            continue
        results.append(result)
    print()

    print_report(results, notes)


if __name__ == "__main__":
    main()
