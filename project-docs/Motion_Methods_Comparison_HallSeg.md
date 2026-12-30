# Motion Detection Methods Compared: HallSeg

## What Was Tested

The camera system runs a simple motion check first, and sends only frames with movement to the AI. We tested whether another kind of motion check does this better than the one we use now.

One CCTV recording (HallSeg), about 9 minutes, at 5 frames every second: **2,671 frames**. 802 of them had something in them.

"Something" means a person, car, motorcycle, bus, truck, cat or dog.

**Recommendation: keep our recommended setting.** 8 settings (Frigate motion, KNN) did send fewer frames without missing more over the whole video, but the gain is small: at most 25 frames (2.8%). They were found by trying many settings on this same video, and on its second half 8 of the 8 missed more frames than the recommended setting. A KNN setting chosen this way on the first half only sent 356 frames on the second half and missed 36, against 417 sent and 0 missed for the recommended setting.

If only *movement* matters, some methods do save more on this video (Frame difference, SSIM, MOG2, KNN). The biggest saving is MOG2: 717 frames sent against 886, with 17 moving frames missed against 18. The price is that it misses 140 frames with something in them, against 18, mostly people who have stopped moving.

We also chose each method's setting on the first half of the video and tested it on the second half. There the other methods missed 2 to 14 frames with movement, and the recommended setting missed 0.

## Same Safety on Movement: Who Saves More?

Each method's most saving setting that misses no more moving frames than the recommended setting, in a similar or lower time. A dash means the method has no such setting.

|  | Recommended setting | Frigate, tuned here | Frame difference | SSIM | MOG2 | KNN | Optical flow | Codec motion vectors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Frames sent to the AI** | 886 | 877 | 809 | 768 | 717 | 745 | 2,583 | - |
| Moving frames missed | 18 | 17 | 18 | 17 | 17 | 18 | 5 | - |
| Still-in-one-place frames missed | 0 | 1 | 116 | 119 | 123 | 103 | 9 | - |
| Appearances picked up | 8 of 8 | 8 of 8 | 8 of 8 | 8 of 8 | 8 of 8 | 8 of 8 | 8 of 8 | - |
| Motion check time per frame | 0.44 ms | 0.43 ms | 0.09 ms | 0.29 ms | 0.38 ms | 0.19 ms | 0.38 ms | - |

## Best of Each Method Compared

Each new method was tried with many settings, and only its best one is shown. *Faster / Similar / Slower* compares processing time with the recommended setting (within 15% counts as similar).

|  | Current setting | Recommended setting | Frame difference | SSIM | MOG2 | KNN | Optical flow | Codec motion vectors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frames examined | 2,671 | 2,671 | 2,671 | 2,671 | 2,671 | 2,671 | 2,671 | 2,671 |
| **Frames sent to the AI** | 1,063 | 886 | 659 | 654 | 645 | 705 | 660 | 867 |
| Frames skipped (work saved) | 1,608 (60.2%) | 1,785 (66.8%) | 2,012 (75.3%) | 2,017 (75.5%) | 2,026 (75.9%) | 1,966 (73.6%) | 2,011 (75.3%) | 1,804 (67.5%) |
| Sent frames with nothing in them | 291 | 102 | 28 | 25 | 23 | 36 | 25 | 226 |
| Frames with something, picked up | 772 (96.3%) | 784 (97.8%) | 631 (78.7%) | 629 (78.4%) | 622 (77.6%) | 669 (83.4%) | 635 (79.2%) | 641 (79.9%) |
| Frames with something, missed | 30 (3.7%) | 18 (2.2%) | 171 (21.3%) | 173 (21.6%) | 180 (22.4%) | 133 (16.6%) | 167 (20.8%) | 161 (20.1%) |
| ... something was moving | 30 (3.7%) | 18 (2.2%) | 41 (5.1%) | 40 (5.0%) | 42 (5.2%) | 28 (3.5%) | 35 (4.4%) | 42 (5.2%) |
| ... everything staying in one place | 0 (0.0%) | 0 (0.0%) | 130 (16.2%) | 133 (16.6%) | 138 (17.2%) | 105 (13.1%) | 132 (16.5%) | 119 (14.8%) |
| Appearances picked up | 8 of 8 | 8 of 8 | 8 of 8 | 8 of 8 | 8 of 8 | 8 of 8 | 8 of 8 | 8 of 8 |
| Motion check time per frame | 0.45 ms | 0.44 ms | 0.09 ms | 0.16 ms | 0.38 ms | 0.39 ms | 1.79 ms | 0.79 ms |
| **Speed against recommended** | Similar | (reference) | Faster | Faster | Similar | Similar | Slower | Slower |

Codec motion vectors come from the video decoder. They are not available when the video is decoded by the graphics chip, as it normally is on the target device.

## Was Anything Lost?

### All people, vehicles and animals

|  | Current setting | Recommended setting | Frame difference | SSIM | MOG2 | KNN | Optical flow | Codec motion vectors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frames with something | 802 | 802 | 802 | 802 | 802 | 802 | 802 | 802 |
| Picked up | 772 (96.3%) | 784 (97.8%) | 631 (78.7%) | 629 (78.4%) | 622 (77.6%) | 669 (83.4%) | 635 (79.2%) | 641 (79.9%) |
| Missed | 30 (3.7%) | 18 (2.2%) | 171 (21.3%) | 173 (21.6%) | 180 (22.4%) | 133 (16.6%) | 167 (20.8%) | 161 (20.1%) |
| ... something was moving | 30 (3.7%) | 18 (2.2%) | 41 (5.1%) | 40 (5.0%) | 42 (5.2%) | 28 (3.5%) | 35 (4.4%) | 42 (5.2%) |
| ... everything staying in one place | 0 (0.0%) | 0 (0.0%) | 130 (16.2%) | 133 (16.6%) | 138 (17.2%) | 105 (13.1%) | 132 (16.5%) | 119 (14.8%) |

### People only

|  | Current setting | Recommended setting | Frame difference | SSIM | MOG2 | KNN | Optical flow | Codec motion vectors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frames with a person | 802 | 802 | 802 | 802 | 802 | 802 | 802 | 802 |
| Picked up | 772 (96.3%) | 784 (97.8%) | 631 (78.7%) | 629 (78.4%) | 622 (77.6%) | 669 (83.4%) | 635 (79.2%) | 641 (79.9%) |
| Missed | 30 (3.7%) | 18 (2.2%) | 171 (21.3%) | 173 (21.6%) | 180 (22.4%) | 133 (16.6%) | 167 (20.8%) | 161 (20.1%) |
| ... a person was moving | 30 (3.7%) | 18 (2.2%) | 41 (5.1%) | 40 (5.0%) | 42 (5.2%) | 28 (3.5%) | 35 (4.4%) | 42 (5.2%) |
| ... people staying in one place | 0 (0.0%) | 0 (0.0%) | 130 (16.2%) | 133 (16.6%) | 138 (17.2%) | 105 (13.1%) | 132 (16.5%) | 119 (14.8%) |

## Was Any Appearance Missed Completely?

An *appearance* is a stretch of time with something in view, ending after more than 3 seconds with nothing. It counts as picked up if at least one of its frames was sent to the AI.

|  | Current setting | Recommended setting | Frame difference | SSIM | MOG2 | KNN | Optical flow | Codec motion vectors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Appearances | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 |
| Picked up at least once | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 |
| **Missed completely** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Technical Details

Generated by `scripts/benchmark_motion_methods.py` on 2026-12-28T11:11:17Z. Video codec: `h264`, motion input 720x576.

### Quality rule

A combination qualifies if it picks up every appearance, catches at least as many moving visits as the recommended setting (9 of 9), and its moving-frame recall is no more than 2 points below the current setting's (95.2%). The best one sends the fewest frames; within a whole percent, more moving visits and higher moving recall decide. To *beat* the recommended setting it must also send fewer frames, miss no more moving frames, and take at most 15% longer.

### Winning settings

| Method | Combinations tried | Qualified | Best setting |
|---|---:|---:|---:|
| Frigate motion | 144 | 52 | `threshold=45, contour_area=20, frame_height=75` |
| Frame difference | 315 | 19 | `frame_height=150, blur_ksize=3, threshold=35, contour_area=10` |
| SSIM | 252 | 208 | `frame_height=100, win_size=11, ssim_diff_thresh=0.2, min_area=50` |
| MOG2 | 360 | 258 | `frame_height=150, history=100, varThreshold=16, detectShadows=True, contour_area=75` |
| KNN | 360 | 252 | `frame_height=150, history=100, dist2Threshold=200, detectShadows=True, contour_area=75` |
| Optical flow | 225 | 9 | `frame_height=100, winsize=9, mag_threshold=0.5, min_moving_pct=0.01` |
| Codec motion vectors | 100 | 59 | `mv_mag_threshold=8.0, min_mv_blocks=3, min_block_pct=0.002` |

`Frigate motion` here is our current detector tuned on this one video. It is a fair yardstick for the other methods, which were also tuned on it.

### Top 3 per method

Pareto results (frames sent, moving visits, moving recall, entry delay) among qualifying combinations. Entry delay is in 5 FPS frames.

| Result | Setting | Sent | Empty sent | Recall (all) | Recall (moving) | Moving visits | Delay | ms/frame | CPU <= recommended |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Current | `threshold=30, contour_area=10, frame_height=100` | 1,063 | 291 | 96.3% | 95.2% | 9 of 9 | 3.2 | 0.45 | no |
| Recommended | `threshold=40, contour_area=20, frame_height=100` | 886 | 102 | 97.8% | 97.1% | 9 of 9 | 1.7 | 0.44 | yes |
| Frigate motion #1 | `threshold=45, contour_area=20, frame_height=75` | 770 | 49 | 89.9% | 93.5% | 9 of 9 | 2.2 | 0.35 | yes |
| Frigate motion #2 | `threshold=40, contour_area=10, frame_height=50` | 812 | 64 | 93.3% | 94.2% | 9 of 9 | 2.2 | 0.31 | yes |
| Frigate motion #3 | `threshold=45, contour_area=35, frame_height=100` | 796 | 53 | 92.6% | 94.1% | 9 of 9 | 2.0 | 0.47 | no |
| Frame difference #1 | `frame_height=150, blur_ksize=3, threshold=35, contour_area=10` | 659 | 28 | 78.7% | 93.5% | 9 of 9 | 0.4 | 0.09 | yes |
| Frame difference #2 | `frame_height=150, blur_ksize=3, threshold=30, contour_area=10` | 707 | 60 | 80.7% | 95.2% | 9 of 9 | 0.4 | 0.10 | yes |
| Frame difference #3 | `frame_height=150, blur_ksize=5, threshold=25, contour_area=10` | 696 | 59 | 79.4% | 94.2% | 9 of 9 | 0.4 | 0.11 | yes |
| SSIM #1 | `frame_height=100, win_size=11, ssim_diff_thresh=0.2, min_area=50` | 654 | 25 | 78.4% | 93.6% | 9 of 9 | 0.8 | 0.16 | yes |
| SSIM #2 | `frame_height=50, win_size=11, ssim_diff_thresh=0.08, min_area=20` | 648 | 19 | 78.4% | 93.3% | 9 of 9 | 0.8 | 0.08 | yes |
| SSIM #3 | `frame_height=50, win_size=5, ssim_diff_thresh=0.08, min_area=35` | 679 | 29 | 81.0% | 95.4% | 9 of 9 | 0.7 | 0.07 | yes |
| MOG2 #1 | `frame_height=150, history=100, varThreshold=16, detectShadows=True, contour_area=75` | 645 | 23 | 77.6% | 93.3% | 9 of 9 | 0.6 | 0.38 | yes |
| MOG2 #2 | `frame_height=100, history=100, varThreshold=25, detectShadows=True, contour_area=35` | 678 | 43 | 79.2% | 94.7% | 9 of 9 | 0.4 | 0.18 | yes |
| MOG2 #3 | `frame_height=50, history=100, varThreshold=40, detectShadows=True, contour_area=10` | 674 | 41 | 78.9% | 94.1% | 9 of 9 | 0.7 | 0.06 | yes |
| KNN #1 | `frame_height=150, history=100, dist2Threshold=200, detectShadows=True, contour_area=75` | 705 | 36 | 83.4% | 95.5% | 9 of 9 | 0.6 | 0.39 | yes |
| KNN #2 | `frame_height=100, history=100, dist2Threshold=600, detectShadows=False, contour_area=50` | 704 | 39 | 82.9% | 94.6% | 9 of 9 | 0.9 | 0.17 | yes |
| KNN #3 | `frame_height=150, history=100, dist2Threshold=1000, detectShadows=False, contour_area=75` | 687 | 26 | 82.4% | 94.2% | 9 of 9 | 0.9 | 0.35 | yes |
| Optical flow #1 | `frame_height=100, winsize=9, mag_threshold=0.5, min_moving_pct=0.01` | 660 | 25 | 79.2% | 94.4% | 9 of 9 | 0.7 | 1.79 | no |
| Optical flow #2 | `frame_height=100, winsize=15, mag_threshold=0.5, min_moving_pct=0.005` | 658 | 23 | 79.2% | 93.9% | 9 of 9 | 0.7 | 1.79 | no |
| Optical flow #3 | `frame_height=100, winsize=15, mag_threshold=0.5, min_moving_pct=0.002` | 695 | 53 | 80.0% | 94.4% | 9 of 9 | 0.6 | 1.80 | no |
| Codec motion vectors #1 | `mv_mag_threshold=8.0, min_mv_blocks=3, min_block_pct=0.002` | 867 | 226 | 79.9% | 93.3% | 9 of 9 | 0.6 | 0.79 | no |
| Codec motion vectors #2 | `mv_mag_threshold=5.0, min_mv_blocks=10, min_block_pct=0.005` | 869 | 225 | 80.3% | 94.7% | 9 of 9 | 0.4 | 0.79 | no |
| Codec motion vectors #3 | `mv_mag_threshold=5.0, min_mv_blocks=10, min_block_pct=0.002` | 985 | 322 | 82.7% | 96.0% | 9 of 9 | 0.4 | 0.79 | no |

### Settings that sent fewer and missed no more (whole video)

| Setting | Sent | Missed | First half sent / missed | Second half sent / missed |
|---|---:|---:|---:|---:|
| Frigate motion: `threshold=40, contour_area=20, frame_height=100` | 886 | 18 | 469 / 18 | 417 / 0 |
| KNN: `frame_height=150, history=500, dist2Threshold=400, detectShadows=True, contour_area=50` | 861 | 18 | 462 / 3 | 399 / 15 |
| KNN: `frame_height=150, history=500, dist2Threshold=1000, detectShadows=False, contour_area=50` | 864 | 17 | 461 / 4 | 403 / 13 |
| KNN: `frame_height=150, history=500, dist2Threshold=1000, detectShadows=True, contour_area=35` | 866 | 17 | 461 / 4 | 405 / 13 |
| KNN: `frame_height=150, history=500, dist2Threshold=200, detectShadows=True, contour_area=50` | 867 | 15 | 464 / 4 | 403 / 11 |
| KNN: `frame_height=100, history=500, dist2Threshold=1000, detectShadows=True, contour_area=20` | 874 | 17 | 465 / 6 | 409 / 11 |
| Frigate motion: `threshold=45, contour_area=10, frame_height=100` | 877 | 18 | 472 / 17 | 405 / 1 |
| KNN: `frame_height=50, history=500, dist2Threshold=600, detectShadows=False, contour_area=10` | 882 | 10 | 472 / 5 | 410 / 5 |
| KNN: `frame_height=150, history=500, dist2Threshold=600, detectShadows=True, contour_area=35` | 882 | 13 | 473 / 1 | 409 / 12 |

### Settings in the same-safety table

| Result | Setting | Sent | Empty sent | Recall (all) | Recall (moving) | Moving visits | Delay | ms/frame | CPU <= recommended |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frigate motion | `threshold=45, contour_area=10, frame_height=100` | 877 | 93 | 97.8% | 97.3% | 9 of 9 | 1.6 | 0.43 | yes |
| Frame difference | `frame_height=150, blur_ksize=3, threshold=15, contour_area=20` | 809 | 141 | 83.3% | 97.1% | 9 of 9 | 0.4 | 0.09 | yes |
| SSIM | `frame_height=150, win_size=11, ssim_diff_thresh=0.15, min_area=35` | 768 | 102 | 83.0% | 97.3% | 9 of 9 | 0.3 | 0.29 | yes |
| MOG2 | `frame_height=150, history=100, varThreshold=16, detectShadows=True, contour_area=50` | 717 | 55 | 82.5% | 97.3% | 9 of 9 | 0.1 | 0.38 | yes |
| KNN | `frame_height=100, history=100, dist2Threshold=200, detectShadows=True, contour_area=35` | 745 | 64 | 84.9% | 97.1% | 9 of 9 | 0.4 | 0.19 | yes |
| Optical flow | `frame_height=50, winsize=9, mag_threshold=0.5, min_moving_pct=0.005` | 2,583 | 1,795 | 98.3% | 99.2% | 9 of 9 | 0.1 | 0.38 | yes |

### Best within the recommended setting's CPU time

Chosen using a timing pass on the first minute, then timed again in full.

| Result | Setting | Sent | Empty sent | Recall (all) | Recall (moving) | Moving visits | Delay | ms/frame | CPU <= recommended |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frigate motion | `threshold=45, contour_area=20, frame_height=75` | 770 | 49 | 89.9% | 93.5% | 9 of 9 | 2.2 | 0.35 | yes |
| Frame difference | `frame_height=150, blur_ksize=3, threshold=35, contour_area=10` | 659 | 28 | 78.7% | 93.5% | 9 of 9 | 0.4 | 0.09 | yes |
| SSIM | `frame_height=100, win_size=11, ssim_diff_thresh=0.2, min_area=50` | 654 | 25 | 78.4% | 93.6% | 9 of 9 | 0.8 | 0.16 | yes |
| MOG2 | `frame_height=150, history=100, varThreshold=16, detectShadows=True, contour_area=75` | 645 | 23 | 77.6% | 93.3% | 9 of 9 | 0.6 | 0.38 | yes |
| KNN | `frame_height=150, history=100, dist2Threshold=200, detectShadows=True, contour_area=75` | 705 | 36 | 83.4% | 95.5% | 9 of 9 | 0.6 | 0.39 | yes |
| Optical flow | `frame_height=50, winsize=9, mag_threshold=0.5, min_moving_pct=0.005` | 2,583 | 1,795 | 98.3% | 99.2% | 9 of 9 | 0.1 | 0.38 | yes |

### Picked on the first half, scored on the second

Each method's setting is chosen on the first half of the video only, then scored on footage it was not chosen on.

Chosen by the quality rule:

| Method | Sent | Moving frames missed | Moving visits | Appearances |
|---|---:|---:|---:|---:|
| Frigate motion | 351 of 1,336 | 10 | 3 of 3 | 2 of 2 |
| Frame difference | 275 of 1,336 | 13 | 3 of 3 | 2 of 2 |
| SSIM | 277 of 1,336 | 12 | 3 of 3 | 2 of 2 |
| MOG2 | 269 of 1,336 | 13 | 3 of 3 | 2 of 2 |
| KNN | 276 of 1,336 | 16 | 3 of 3 | 2 of 2 |
| Optical flow | 274 of 1,336 | 13 | 3 of 3 | 2 of 2 |
| Codec motion vectors | 341 of 1,336 | 8 | 3 of 3 | 2 of 2 |
| Current setting | 465 of 1,336 | 0 | 3 of 3 | 2 of 2 |
| Recommended setting | 417 of 1,336 | 0 | 3 of 3 | 2 of 2 |

Chosen as in the same-safety table (no more moving frames missed):

| Method | Sent | Moving frames missed | Moving visits | Appearances |
|---|---:|---:|---:|---:|
| Frigate motion | 417 of 1,336 | 0 | 3 of 3 | 2 of 2 |
| Frame difference | 334 of 1,336 | 5 | 3 of 3 | 2 of 2 |
| SSIM | 299 of 1,336 | 5 | 3 of 3 | 2 of 2 |
| MOG2 | 301 of 1,336 | 2 | 3 of 3 | 2 of 2 |
| KNN | 356 of 1,336 | 14 | 3 of 3 | 2 of 2 |
| Optical flow | 375 of 1,336 | 5 | 3 of 3 | 2 of 2 |
| Codec motion vectors | 474 of 1,336 | 3 | 3 of 3 | 2 of 2 |
| Current setting | 465 of 1,336 | 0 | 3 of 3 | 2 of 2 |
| Recommended setting | 417 of 1,336 | 0 | 3 of 3 | 2 of 2 |

### How each method decides

- All methods shrink the grayscale frame with nearest-neighbour resizing and ignore the top 3% and bottom 1% (the default on-screen-text margins).
- Frame difference: Gaussian blur, difference from the previous 5 FPS frame, threshold, one dilation, largest patch over `contour_area`.
- SSIM: plain OpenCV box-filter SSIM against the previous frame (`skimage` is not installed). Pixels with `1 - SSIM` over the threshold, one dilation, largest patch over `min_area`.
- MOG2 / KNN: OpenCV background subtractor, shadows dropped, one dilation, largest patch over `contour_area`. No blur.
- Optical flow: Farneback between 5 FPS frames; the share of pixels moving more than `mag_threshold` must reach `min_moving_pct`.
- Frigate motion: `ImprovedMotionDetector`, including its start-up calibration and contrast stretch. The other methods have neither.

### How codec motion vectors were extracted

PyAV, single thread, decoder option `flags2=+export_mvs`; vectors read from each frame's `MOTION_VECTORS` side data. Every source frame since the previous 5 FPS sample is checked, and one passing frame sends the sample. Key frames carry no vectors. Cost per 5 FPS frame: 0.75 ms to read them plus 0.04 ms of extra decode time. Decoding itself is not counted for any method.

### Limits

- `HallSeg.mp4` only: one indoor camera, one scene, one lens and codec setting. No outdoor, night/IR, rain or foliage conditions were isolated.
- Only 8 appearances and 9 moving visits, so these two measures barely separate the methods.
- Hundreds of settings were tried per method and the best reported, on the footage used to score it. The two Frigate baselines were not tuned on it.
- Times are from a laptop processor, one thread, and vary with load. The target device (N100) will be slower.
- Codec vectors depend on how the camera encodes video.

## Good to Know

- What is in each frame was decided by the AI detector, not checked by a person. It can overlook small or distant objects, or see one that is not there.
- Motion detection cannot see something that is not moving. In live use the system also keeps following objects it has already found, which this test did not include.
- One recording is not enough to change the system. A method that does well here needs testing on other cameras, at night and in bad weather.
