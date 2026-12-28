# Motion Detection Test Results

## What Was Tested

The camera system does not run the AI detector on every frame. A simple motion check runs first, and only frames where something moves are sent to the AI. Fewer frames sent means less load on the device. The risk is that a frame with something in it gets skipped.

We tested 6 CCTV recordings, about 45 minutes in total, looking at 5 frames every second: **13,511 frames**. We compared the current setting with a recommended one.

"Something" means a person, car, motorcycle, bus, truck, cat or dog.

| Setting | threshold | contour_area | frame_height |
|---|---:|---:|---:|
| Current | 30 | 10 | 100 |
| Recommended | 40 | 20 | 100 |

## Frames Sent to the AI

| | Current setting | Recommended setting |
|---|---:|---:|
| Frames examined | 13,511 | 13,511 |
| **Frames sent to the AI detector** | 8,201 | 6,973 |
| Frames skipped (work saved) | 5,310 | 6,538 |
| Sent frames that had nothing in them | 3,156 | 2,056 |

The recommended setting sends **1,228 fewer frames** (15.0% less work for the AI).

## Was Anything Lost?

### All people, vehicles and animals

| | Current setting | Recommended setting |
|---|---:|---:|
| Frames with something in them | 6,104 | 6,104 |
| Correctly picked up by motion | 5,045 (82.7%) | 4,917 (80.6%) |
| **Missed** | 1,059 (17.3%) | 1,187 (19.4%) |
| ... of which something was moving | 205 (3.4%) | 217 (3.6%) |
| ... of which everything was staying in one place | 854 (14.0%) | 970 (15.9%) |

### People only

| | Current setting | Recommended setting |
|---|---:|---:|
| Frames with a person in them | 5,975 | 5,975 |
| Correctly picked up by motion | 4,936 (82.6%) | 4,805 (80.4%) |
| **Missed** | 1,039 (17.4%) | 1,170 (19.6%) |
| ... of which a person was moving | 185 (3.1%) | 200 (3.3%) |
| ... of which people were staying in one place | 854 (14.3%) | 970 (16.2%) |

## Was Any Appearance Missed Completely?

A missed frame is one fifth of a second, so a missed frame does not mean a missed person. An *appearance* is a stretch of time with something in view, ending after more than 3 seconds with nothing. It counts as picked up if at least one of its frames was sent to the AI.

| | Current setting | Recommended setting |
|---|---:|---:|
| Appearances | 38 | 38 |
| Picked up at least once | 38 | 38 |
| **Missed completely** | 0 | 0 |

## Camera by Camera (Recommended Setting)

| Recording | Frames examined | Frames sent | Frames with something | Picked up | Missed | Missed % |
|---|---:|---:|---:|---:|---:|---:|
| HallSeg | 2,671 | 886 | 802 | 784 | 18 | 2.2% |
| HallWide | 2,671 | 1,265 | 943 | 900 | 43 | 4.6% |
| PC | 2,672 | 1,854 | 1,337 | 1,297 | 40 | 3.0% |
| PF | 2,671 | 1,548 | 741 | 690 | 51 | 6.9% |
| Showroom | 2,671 | 1,308 | 2,151 | 1,134 | 1,017 | 47.3% |
| cam3_vehicle_anpr | 155 | 112 | 130 | 112 | 18 | 13.8% |
| **Total** | **13,511** | **6,973** | **6,104** | **4,917** | **1,187** | **19.4%** |

**Most missed frames come from one camera, Showroom:** 1,017 of the 1,187. In 933 of them everything in view was staying in one place. On the other recordings together, 170 (4.3%) of the frames with something in them were missed.

## Top 5 Settings Compared

The five settings below send the fewest frames among those that pass our quality rule (see Technical Details). Top 1 is the recommended setting.

Out of 13,511 frames examined, 6,104 had something in them and 5,975 had a person.

|  | Current | Top 1 (recommended) | Top 2 | Top 3 | Top 4 | Top 5 |
|---|---:|---:|---:|---:|---:|---:|
| Frames sent to the AI | 8,201 | 6,973 | 6,970 | 7,415 | 7,377 | 7,744 |
| Frames skipped | 5,310 | 6,538 | 6,541 | 6,096 | 6,134 | 5,767 |
| Sent frames with nothing in them | 3,156 | 2,056 | 2,064 | 2,439 | 2,415 | 2,738 |
| Frames with something, picked up | 5,045 (82.7%) | 4,917 (80.6%) | 4,906 (80.4%) | 4,976 (81.5%) | 4,962 (81.3%) | 5,006 (82.0%) |
| Frames with something, missed | 1,059 (17.3%) | 1,187 (19.4%) | 1,198 (19.6%) | 1,128 (18.5%) | 1,142 (18.7%) | 1,098 (18.0%) |
| ... of which something was moving | 205 (3.4%) | 217 (3.6%) | 242 (4.0%) | 209 (3.4%) | 218 (3.6%) | 187 (3.1%) |
| Frames with a person, picked up | 4,936 (82.6%) | 4,805 (80.4%) | 4,794 (80.2%) | 4,865 (81.4%) | 4,851 (81.2%) | 4,897 (82.0%) |
| Frames with a person, missed | 1,039 (17.4%) | 1,170 (19.6%) | 1,181 (19.8%) | 1,110 (18.6%) | 1,124 (18.8%) | 1,078 (18.0%) |
| ... of which a person was moving | 185 (3.1%) | 200 (3.3%) | 225 (3.8%) | 191 (3.2%) | 200 (3.3%) | 167 (2.8%) |
| Appearances picked up | 38 of 38 | 38 of 38 | 38 of 38 | 38 of 38 | 38 of 38 | 38 of 38 |

### Camera by camera: frames sent / frames missed

| Recording | Current | Top 1 (recommended) | Top 2 | Top 3 | Top 4 | Top 5 |
|---|---:|---:|---:|---:|---:|---:|
| HallSeg (802 with something) | 1,063 / 30 | 886 / 18 | 890 / 17 | 938 / 16 | 931 / 15 | 986 / 14 |
| HallWide (943 with something) | 1,426 / 7 | 1,265 / 43 | 1,260 / 42 | 1,306 / 29 | 1,301 / 25 | 1,371 / 21 |
| PC (1,337 with something) | 2,257 / 48 | 1,854 / 40 | 1,869 / 40 | 2,016 / 43 | 2,022 / 43 | 2,159 / 44 |
| PF (741 with something) | 1,883 / 43 | 1,548 / 51 | 1,525 / 56 | 1,662 / 49 | 1,644 / 54 | 1,724 / 40 |
| Showroom (2,151 with something) | 1,463 / 910 | 1,308 / 1,017 | 1,314 / 1,025 | 1,382 / 972 | 1,368 / 986 | 1,395 / 958 |
| cam3_vehicle_anpr (130 with something) | 109 / 21 | 112 / 18 | 112 / 18 | 111 / 19 | 111 / 19 | 109 / 21 |

## Technical Details

### Setting values

| Parameter | Current | Top 1 (recommended) | Top 2 | Top 3 | Top 4 | Top 5 |
|---|---:|---:|---:|---:|---:|---:|
| threshold | 30 | 40 | 40 | 35 | 35 | 35 |
| contour_area | 10 | 20 | 50 | 20 | 50 | 10 |
| frame_height | 100 | 100 | 150 | 100 | 150 | 100 |

- `threshold`: how much a pixel's brightness (0-255) must change to count.
- `contour_area`: the smallest patch of changed pixels that counts as motion, measured on the shrunken motion image.
- `frame_height`: the height in pixels the frame is shrunk to for the motion check.

### Measured results

| Measure | Current | Top 1 (recommended) | Top 2 | Top 3 | Top 4 | Top 5 |
|---|---:|---:|---:|---:|---:|---:|
| Frames sent | 60.7% | 51.6% | 51.6% | 54.9% | 54.6% | 57.3% |
| Work saved | 39.3% | 48.4% | 48.4% | 45.1% | 45.4% | 42.7% |
| Empty frames that were still sent | 42.6% | 27.8% | 27.9% | 32.9% | 32.6% | 37.0% |
| Recall, all target frames | 82.7% | 80.6% | 80.4% | 81.5% | 81.3% | 82.0% |
| Recall, moving target frames | 95.3% | 95.0% | 94.5% | 95.2% | 95.0% | 95.7% |
| Moving visits caught | 53 of 67 | 54 of 67 | 53 of 67 | 53 of 67 | 53 of 67 | 53 of 67 |
| Mean entry delay (frames of 0.2 s) | 1.5 | 1.2 | 1.3 | 1.2 | 1.2 | 1.2 |
| Motion check time per frame | 1.20 ms | 1.07 ms | 1.83 ms | 1.12 ms | 1.73 ms | 1.11 ms |

A *moving target* was not in the same place 10 or 20 seconds earlier or later. A *moving visit* is a run of moving target frames with gaps of 3 s or less; it is stricter than an appearance. Entry delay is how long after a visit starts the first frame is sent. Times were measured on a laptop processor, one thread; the target device will be slower. They vary with laptop load from run to run, so compare them only within this table.

### How the test was run

- Detector used to label frames: YOLOX-s, full frame, score 0.40 or higher.
- Motion check: Frigate's `ImprovedMotionDetector` with the default on-screen-text margins, no masks or focus areas.
- 144 combinations of the three parameters were tried.
- Quality rule for the Top 5: no recording catches fewer moving visits than with the current setting, and moving-frame recall drops by at most 2 points.

## Good to Know

- What is in each frame was decided by the AI detector, not checked by a person. It can overlook small or distant objects, or see one that is not there.
- Motion detection cannot see something that is not moving. In live use the system also keeps following objects it has already found, which this test did not include. So it should miss less than shown here, and send somewhat more frames.
- The recommended setting was chosen using these same recordings. New cameras, night time and bad weather may give different results.
