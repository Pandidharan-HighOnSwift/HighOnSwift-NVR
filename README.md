# HighOnSwift NVR

**An AI video recorder for CCTV cameras.** It watches camera feeds, detects people, vehicles and animals, records the footage, and turns what it sees into readable alerts you can search in plain English.

Welcome to the team. This document is your handover: what the product does, how it is built, how to run it on **macOS, Windows or Linux**, how to demo it on a live camera, what is finished and what is not. Read sections 1 to 3 first. If you only need to **run the demo**, go straight to [section 4](#4-run-the-demo).

---

## Contents

1. [What the product does](#1-what-the-product-does)
2. [Architecture](#2-architecture)
3. [Repository map](#3-repository-map)
4. [Run the demo](#4-run-the-demo)
5. [Add more test videos](#5-add-more-test-videos)
6. [Connect a live camera](#6-connect-a-live-camera)
7. [The demo script: what to show](#7-the-demo-script-what-to-show)
8. [Everyday commands](#8-everyday-commands)
9. [Optional: run the AI worker on a RunPod GPU](#9-optional-run-the-ai-worker-on-a-runpod-gpu)
10. [Developer setup](#10-developer-setup)
11. [What is done, what is not](#11-what-is-done-what-is-not)
12. [Troubleshooting](#12-troubleshooting)
13. [Licensing](#13-licensing)

---

## 1. What the product does

| Feature | What you see | Where in the UI |
| --- | --- | --- |
| Live view and recording | All cameras live; recorded clips of every event | **Live**, **Review** |
| Object detection and tracking | People, cars, bicycles, motorcycles, dogs and cats, each followed with one ID | Everywhere |
| Event log | Sentences such as "Person detected at…" with a snapshot and time | **Intelligence** |
| Live alerts | Pop-ups as things happen, on any page | Everywhere (admin) |
| Cross-camera person tracking | The same person gets the same ID (`P-001`) on different cameras, with their journey and full sighting history | **Intelligence** |
| Face hidden alert | Flags a person whose face is covered or turned away for several frames | **Intelligence** |
| Face recognition | Names enrolled people | **Intelligence** |
| Number plate reading | Reads vehicle plates and lets you search them | **Intelligence** |
| Search by description | Type "a guy in red T-shirt" or "white car"; combine with date, time and camera filters; play the clip and see that person's timeline | **Explore** |
| Zones | Draw an area (for example "Restricted Area") and get an alert when a person, vehicle or animal enters it | **Zones** |
| Motion Focus | Draw a box to limit motion detection to the part of the frame that matters | **Motion Focus** |

The product is a fork of [Frigate NVR](https://github.com/blakeblackshear/frigate) (MIT). It is not affiliated with or endorsed by Frigate, Inc. We replaced the parts that are not licensed for commercial use and added the features above.

**Target hardware in production:** an "Edge Box" at the customer site (Intel N100 with a Hailo-8 AI accelerator), with heavy AI optionally on a cloud GPU.

## 2. Architecture

Four containers, run by Docker Compose:

```mermaid
flowchart LR
    CAM[IP cameras / video files] -->|RTSP| NVR

    subgraph box[Edge box or demo laptop]
        NVR[frigate<br/>video, motion, YOLOX-s, ByteTrack,<br/>recording, API, web UI]
        MQTT[mosquitto<br/>message broker]
        AE[analytics-engine<br/>event log, Re-ID, ANPR,<br/>face hidden, zones, search]
        GPU[gpu-worker<br/>face recognition,<br/>SigLIP 2 search model]
    end

    NVR -->|events| MQTT --> AE
    AE -->|snapshots| NVR
    AE -->|image or text| GPU
    NVR -->|/api/analytics, /ws/alerts| AE
    UI[Browser] --> NVR
```

**How one detection flows through the system**

1. `frigate` decodes each camera. Cheap motion detection decides where to look, so the AI model does not run on every pixel of every frame.
2. **YOLOX-s** finds objects in those regions. **ByteTrack** links them across frames into one tracked "event".
3. `frigate` publishes the event on MQTT (`frigate/events`) and records the video.
4. `analytics-engine` receives it, fetches the snapshot, and writes a readable log line to its SQLite database. It also runs Re-ID (is this a person we have seen?), face-hidden detection, plate reading and zone checks.
5. It sends the snapshot to `gpu-worker`, which turns it into a numeric "fingerprint" (SigLIP 2). Searching by description compares your sentence's fingerprint with these.
6. The browser gets pages from `frigate`, which also forwards `/api/analytics/` and `/ws/alerts` to `analytics-engine`.

**Models in use**

| Job | Model | Runs in |
| --- | --- | --- |
| Object detection | YOLOX-s | frigate |
| Tracking | ByteTrack (algorithm, no weights) | frigate |
| Person Re-ID | OSNet-AIN x1.0 | analytics-engine |
| Face hidden | YuNet | analytics-engine |
| Number plates | Plate detector + fast-plate-ocr (`cct_xs_v2_global`) | analytics-engine |
| Face recognition | YuNet + SFace | gpu-worker |
| Search by description | SigLIP 2 (`google/siglip2-base-patch16-224`) | gpu-worker |

All of them are **already inside the demo images**. There is nothing to download by hand.

**Docker images**

The demo scripts pick and download the right ones. You do not need to type these names.

| Image (`ghcr.io/pandidharan-highonswift/…`) | Used on | Download |
| --- | --- | --- |
| `highonswift-nvr:demo` | macOS (Apple Silicon and Intel), Windows and Linux without an NVIDIA GPU | about 2 GB |
| `highonswift-nvr:demo-nvidia` | Windows and Linux with an NVIDIA GPU | about 5 GB |
| `highonswift-analytics:demo` | every computer | about 0.2 GB |
| `highonswift-gpu-worker:demo-cpu` | every computer (runs on the processor) | about 2 GB |
| `highonswift-gpu-worker:l4-baked` | a rented RunPod GPU only ([section 9](#9-optional-run-the-ai-worker-on-a-runpod-gpu)) | large |

## 3. Repository map

| Path | What is there |
| --- | --- |
| `frigate/` | The NVR backend (Python). Our API additions are in `frigate/api/highonswift_motion.py` |
| `web/` | The web UI (React, TypeScript). Our pages are in `web/src/pages/` |
| `edge-sidecars/analytics-engine/` | Event log, Re-ID, ANPR, alerts, search API |
| `edge-sidecars/gpu-worker/` | The AI inference server |
| `edge-sidecars/sync-sidecar/`, `fleet-agent/` | Send events to a cloud and manage many boxes (production) |
| `docker/main/` | The NVR image, including the nginx config |
| `demo.sh`, `demo.ps1`, `docker-compose.demo*.yml`, `demo/` | **The demo:** `demo.sh` for macOS and Linux, `demo.ps1` for Windows |
| `start.ps1`, `docker-compose.yml`, `docker-compose.override.yml`, `docker-compose.gpu.yml` | Development |
| `start-edge.ps1`, `scripts/start-edge.sh`, `docker-compose.edge.yml` | Production Edge Box |
| `config/` | Example and preset configs. `config/config.yml` is your local dev config (not in git) |

---

## 4. Run the demo

Works on macOS, Windows and Linux. You need **no** Python or Node. About 30 minutes the first time, mostly downloading.

**You need**

- 30 GB of free disk space and at least 8 GB of memory.
- An internet connection for the first start.
- The 5 test videos.

**What to expect from your computer**

| Computer | Detection runs on | Cameras for a smooth demo |
| --- | --- | --- |
| Any Mac | processor | 2 (one test video and your live camera) |
| Windows or Linux **without** an NVIDIA GPU | processor | 2 |
| Windows or Linux **with** an NVIDIA GPU (4 GB or more) | GPU, chosen automatically | 5 (tested on a laptop RTX 3050) |

### Step 1. Install Docker

**macOS**

1. Download Docker Desktop from <https://www.docker.com/products/docker-desktop/>. Choose **Apple Silicon** or **Intel chip** to match your Mac (Apple menu → About This Mac).
2. Open the file, drag Docker into Applications, then open **Docker** and accept the prompts.
3. Docker Desktop → **Settings** → **Resources**: set **Memory** to 10 GB (8 GB if the Mac has only 8 GB) and **CPUs** to as many as offered. Click **Apply & restart**.
4. Wait for **Engine running** at the bottom left.

**Windows 10 or 11**

1. Download Docker Desktop for Windows from <https://www.docker.com/products/docker-desktop/> and install it. Keep **Use WSL 2** ticked. Restart when asked.
2. Open **Docker Desktop** and accept the prompts. If it says WSL is missing or old, open PowerShell as administrator, run `wsl --install` (or `wsl --update`), and restart.
3. Wait for **Engine running** at the bottom left.
4. **NVIDIA GPU only:** update the graphics driver with the NVIDIA app or from <https://www.nvidia.com/drivers>. Nothing else is needed.

**Linux (Ubuntu, Debian, Fedora and similar)**

1. Install Docker Engine with the Compose plugin. The quickest way is Docker's own script ([other ways](https://docs.docker.com/engine/install/)):

```bash
curl -fsSL https://get.docker.com | sudo sh
```

2. Let your user run Docker, then **log out and log in again**:

```bash
sudo usermod -aG docker $USER
```

3. **NVIDIA GPU only:** install the NVIDIA driver and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), then:

```bash
sudo nvidia-ctk runtime configure --runtime=docker
```

```bash
sudo systemctl restart docker
```

Docker must be running every time you use the demo.

### Step 2. Download the code

The same on every system:

1. Open <https://github.com/Pandidharan-HighOnSwift/HighOnSwift-NVR>.
2. Click the green **Code** button → **Download ZIP**.
3. Unpack it: double-click on macOS; right-click → **Extract All** on Windows; right-click → **Extract Here** on Linux.

### Step 3. Open a terminal in the project folder

The project folder is the one that contains `demo.sh` and `demo.ps1`. On Windows, unpacking often puts one folder inside another with the same name: open the inner one.

**macOS:** open **Terminal** (⌘+Space, type `Terminal`). Type `cd ` with a space, drag the project folder onto the window, press Enter.

**Linux:** right-click inside the project folder → **Open in Terminal**.

**Windows:** open the project folder in File Explorer, right-click an empty space → **Open in Terminal** (or click the address bar, type `powershell`, press Enter). Then allow the demo script to run. Do this once in **every new** PowerShell window:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

**All commands below are run in this folder.** Windows commands are for PowerShell.

### Step 4. Add the test videos

Open the `test-videos` folder and drag the 5 `.mp4` files into it.

**macOS**

```bash
mkdir -p test-videos && open test-videos
```

**Windows**

```powershell
New-Item -ItemType Directory -Force test-videos; explorer test-videos
```

**Linux**

```bash
mkdir -p test-videos && xdg-open test-videos
```

A video plays in a loop, as if it were a live camera. **Only one video is added as a camera at the start**; [section 5](#5-add-more-test-videos) adds more.

### Step 5. Start

**macOS and Linux**

```bash
bash demo.sh start
```

**Windows**

```powershell
.\demo.ps1 start
```

The script first says whether it will use an NVIDIA GPU or the processor. The first start downloads several GB. With a GPU, a yellow `GPU device discovery failed` line may appear while it prepares the cameras; it is harmless. It is finished when you see:

```text
Open http://localhost:8080 in your browser.
```

### Step 6. Check that it works

Open <http://localhost:8080> in Chrome, Edge or Safari. Within two or three minutes:

- [ ] One camera on the **Live** page (`hall_seg`, if that video is there)
- [ ] Rows appearing on the **Intelligence** page
- [ ] Results on the **Explore** page when you search `person`

No login is needed at this address. It is only reachable from the same computer.

### Step 7. Stop when finished

**macOS and Linux**

```bash
bash demo.sh stop
```

**Windows**

```powershell
.\demo.ps1 stop
```

Recordings, logs and settings are kept. `start` brings everything back.

> **Do a full rehearsal the day before a client meeting,** on the same computer and the same network. The first start needs internet; later starts do not.

---

## 5. Add more test videos

Any recording can act as a camera. Do section 4 first.

**1. Copy the video into `test-videos`.** Drag it into the folder, or use a command. Replace `myvideo.mp4` with your file:

**macOS and Linux**

```bash
cp ~/Downloads/myvideo.mp4 test-videos/
```

**Windows**

```powershell
Copy-Item "$HOME\Downloads\myvideo.mp4" test-videos\
```

- `.mp4`, `.mov` and `.mkv` work. **H.264** video is the safest choice. If a video does not play in the UI, convert it to H.264 MP4 with [HandBrake](https://handbrake.fr/) (free on all three systems).
- The camera is named after the file: `Front Gate.mp4` becomes `front_gate`. A file with `anpr` or `number_plate` in its name becomes `vehicle_gate`.
- Keep file names without spaces to make typing easier.

**2. Add it as a camera.** One video:

**macOS and Linux**

```bash
bash demo.sh add-video myvideo.mp4
```

**Windows**

```powershell
.\demo.ps1 add-video myvideo.mp4
```

Or every video in the folder at once:

**macOS and Linux**

```bash
bash demo.sh add-videos
```

**Windows**

```powershell
.\demo.ps1 add-videos
```

The NVR restarts (about 30 seconds) and the camera appears on the **Live** page.

**3. Remove it when you no longer want it.** Use the camera name, not the file name. Past recordings and log entries stay.

**macOS and Linux**

```bash
bash demo.sh remove-camera myvideo
```

**Windows**

```powershell
.\demo.ps1 remove-camera myvideo
```

To see the camera names, use `cameras` ([section 8](#8-everyday-commands)).

**How many can run at once?** Two on a processor, five on a laptop NVIDIA GPU. With more, every camera misses detections. A hot or battery-powered laptop manages fewer.

---

## 6. Connect a live camera

Do section 4 first, so the demo is running. The computer and the camera must be on the **same Wi-Fi or network**. Guest and office Wi-Fi often block devices from seeing each other; a phone hotspot that both join is a reliable fallback.

Pick **one** of the three options. Always keep a camera address inside **single quotes**.

### Option A: a phone as the camera (easiest)

**Android phone** (app: *IP Webcam*)

1. Install **IP Webcam** from the Play Store. Open it, scroll to the bottom, tap **Start server**.
2. The screen shows an address like `http://192.168.1.23:8080`.
3. Add `/video` to that address:

**macOS and Linux**

```bash
bash demo.sh add-camera live_cam 'http://192.168.1.23:8080/video'
```

**Windows**

```powershell
.\demo.ps1 add-camera live_cam 'http://192.168.1.23:8080/video'
```

**iPhone** (app: *IP Camera Lite*)

1. Install **IP Camera Lite** from the App Store. Open it and start the server. Allow camera and local network access.
2. The screen shows an RTSP address, a user name and a password (the default is `admin` / `admin`).
3. Use the address shown on your screen. It looks like this:

**macOS and Linux**

```bash
bash demo.sh add-camera live_cam 'rtsp://admin:admin@192.168.1.23:8554/live'
```

**Windows**

```powershell
.\demo.ps1 add-camera live_cam 'rtsp://admin:admin@192.168.1.23:8554/live'
```

Keep the phone plugged in, unlocked, with the app in front.

### Option B: a real CCTV / IP camera

You need the camera's IP address, user name and password. Set its video codec to **H.264** in the camera's own settings. The address depends on the brand:

| Brand | Address |
| --- | --- |
| Hikvision | `rtsp://USER:PASS@IP:554/Streaming/Channels/101` |
| Dahua, CP Plus, Amcrest | `rtsp://USER:PASS@IP:554/cam/realmonitor?channel=1&subtype=0` |
| TP-Link Tapo (create a "camera account" in the Tapo app first) | `rtsp://USER:PASS@IP:554/stream1` |
| Any other | Search "*model name* RTSP URL", or look in the camera's manual |

**macOS and Linux**

```bash
bash demo.sh add-camera front_door 'rtsp://USER:PASS@192.168.1.64:554/Streaming/Channels/101'
```

**Windows**

```powershell
.\demo.ps1 add-camera front_door 'rtsp://USER:PASS@192.168.1.64:554/Streaming/Channels/101'
```

Passwords with characters such as `@` or `#` are handled for you. For a DVR or NVR box, change the channel number: Hikvision `101`, `201`, `301`…; Dahua `channel=1`, `2`, `3`…

### Option C: the computer's own webcam (backup plan)

**1. Install ffmpeg.**

**macOS** (needs [Homebrew](https://brew.sh))

```bash
brew install ffmpeg
```

**Windows** (then open a **new** PowerShell window in the project folder)

```powershell
winget install Gyan.FFmpeg
```

**Linux** (Ubuntu and Debian)

```bash
sudo apt install ffmpeg
```

**2. Create the camera.**

**macOS and Linux**

```bash
bash demo.sh add-camera webcam push
```

**Windows**

```powershell
.\demo.ps1 add-camera webcam push
```

**3. Send the webcam to it.** Keep this window open while demoing. Press Ctrl+C to stop.

**macOS** (click **Allow** when asked for camera access)

```bash
ffmpeg -f avfoundation -framerate 30 -video_size 1280x720 -i "0" -c:v libx264 -preset ultrafast -tune zerolatency -pix_fmt yuv420p -g 30 -f rtsp -rtsp_transport tcp rtsp://127.0.0.1:8554/webcam
```

**Windows.** First find the webcam's name, shown in quotes with `(video)` after it:

```powershell
ffmpeg -hide_banner -list_devices true -f dshow -i dummy
```

Then send it, with your webcam's name in place of `Integrated Camera`:

```powershell
ffmpeg -f dshow -i video="Integrated Camera" -c:v libx264 -preset ultrafast -tune zerolatency -pix_fmt yuv420p -g 30 -f rtsp -rtsp_transport tcp rtsp://127.0.0.1:8554/webcam
```

**Linux**

```bash
ffmpeg -f v4l2 -framerate 30 -video_size 1280x720 -i /dev/video0 -c:v libx264 -preset ultrafast -tune zerolatency -pix_fmt yuv420p -g 30 -f rtsp -rtsp_transport tcp rtsp://127.0.0.1:8554/webcam
```

### After adding a camera

The command first connects to the camera. If it cannot, **nothing is changed** and it tells you why. If it can, it restarts the NVR (about 30 seconds) and the camera appears on the **Live** page. Remove it with `remove-camera live_cam` ([section 8](#8-everyday-commands)).

---

## 7. The demo script: what to show

About 10 minutes, with two cameras: `hall_seg` (video) and your live camera. Have the demo running for at least 15 minutes beforehand so there is history to search.

**Just before the client arrives**

- [ ] Plug in the charger and close other apps.
- [ ] `cameras` ([section 8](#8-everyday-commands)) shows two cameras: `hall_seg` and your live camera.
- [ ] Open the system notices (bottom of the window) and mute them with the bell icon. Notices about skipped frames or usage statistics are normal.
- [ ] An "Onnx is slow" or "Onnx is very slow" message at the bottom of the window is **expected** without an NVIDIA GPU. If asked: production runs on dedicated hardware.

**The walkthrough**

1. **Live.** "These are the cameras." Open the live camera and walk in front of it.
2. **Intelligence.** Show the new log line and the pop-up alert for what just happened.
3. **Zones.** Choose the live camera, drag a rectangle over part of the scene, name it `Restricted Area`, tick **Person**, click **Save**. Walk into it. A "Person entered Restricted Area" alert appears.
4. **Explore.** Type what you are wearing, for example `person in black shirt`. Click a result, play the clip, and show the timeline of earlier and later sightings. Then narrow it with the date, time and camera filters.
5. **Intelligence → cross-camera.** Show the same `P-00x` ID on two cameras, and its journey. The test videos were filmed in the same building, so before the meeting run two of them together for 15 minutes (`add-video HallWide.mp4`), then remove the second one. Its log entries stay.
6. **Face hidden.** Cover your face or turn away for a few seconds.
7. **Face recognition** (set up beforehand). Put a clear face photo named after the person into the `enrolled-faces` folder, for example `enrolled-faces/Priya.jpg`. It is picked up within a minute.
8. **Number plates.** Before the meeting, run a video that shows vehicle plates clearly for a few minutes (`add-video cam3_vehicle_anpr.mp4`), then remove it (`remove-camera vehicle_gate`). In the demo, search one of its plates on the **Intelligence** page.
9. **Motion Focus.** Draw a box around a doorway: "the system only reacts to movement here, which cuts false alarms".

**To show the operator (non-admin) experience:** open <https://localhost:8971>, accept the self-signed certificate warning, and sign in as `admin`. Get the first password with the `password` command ([section 8](#8-everyday-commands)). Create a user with the **viewer** role under **Settings → Users**, then sign in as that user. A viewer can use Explore search and Zones but not the admin pages.

Things worth knowing before you present:

- The detector does not look at every frame, especially on a processor. A quick movement can be missed: walk at a normal pace and stay in view for a few seconds.
- Face recognition and plate reading need the face or plate to be reasonably large and sharp. Stand 1 to 3 metres from the camera.
- Search ranks the closest matches. It does not promise that every result is correct.

---

## 8. Everyday commands

| What it does | macOS and Linux | Windows |
| --- | --- | --- |
| Start everything | `bash demo.sh start` | `.\demo.ps1 start` |
| Stop, keep the data | `bash demo.sh stop` | `.\demo.ps1 stop` |
| Show which parts are running | `bash demo.sh status` | `.\demo.ps1 status` |
| Recent logs of all parts | `bash demo.sh logs` | `.\demo.ps1 logs` |
| Logs of one part | `bash demo.sh logs frigate` | `.\demo.ps1 logs frigate` |
| List cameras | `bash demo.sh cameras` | `.\demo.ps1 cameras` |
| Add a live camera | `bash demo.sh add-camera <name> '<url>'` | `.\demo.ps1 add-camera <name> '<url>'` |
| Add one test video | `bash demo.sh add-video <file>` | `.\demo.ps1 add-video <file>` |
| Add all test videos | `bash demo.sh add-videos` | `.\demo.ps1 add-videos` |
| Remove a camera | `bash demo.sh remove-camera <name>` | `.\demo.ps1 remove-camera <name>` |
| First-start `admin` password | `bash demo.sh password` | `.\demo.ps1 password` |
| **Delete** all recordings, logs, users, zones and cameras | `bash demo.sh reset` | `.\demo.ps1 reset` |

The parts are `frigate`, `analytics-engine`, `gpu-worker` and `mosquitto`. A camera name uses lower case letters, digits and `_`.

Addresses while running:

| Address | What it is |
| --- | --- |
| <http://localhost:8080> | Web UI, no login (use this for the demo) |
| <https://localhost:8971> | Web UI with login |
| <http://localhost:8100> | Analytics API |

**Settings** go in a file named `.env` in the project folder, one per line:

| Setting | Use |
| --- | --- |
| `DEMO_UI_PORT=8090` | Change the web port |
| `DEMO_HARDWARE=cpu` | Do not use the NVIDIA GPU (`gpu` forces it) |

Run `start` again after changing them. The camera config the demo uses is `demo/runtime/config/config.yml`.

## 9. Optional: run the AI worker on a RunPod GPU

Not needed for the demo. It makes face recognition and search indexing faster. It does **not** speed up object detection.

1. In the [RunPod console](https://console.runpod.io), create a Pod with an NVIDIA GPU (an L4 is enough).
   - **Container image:** `ghcr.io/pandidharan-highonswift/highonswift-gpu-worker:l4-baked`
   - **Expose HTTP port:** `8000`
   - **Environment variable:** `INFERENCE_API_KEY` = a long random string you choose
   - **Container disk:** 40 GB
2. When it is running, open `https://<pod-id>-8000.proxy.runpod.net/health`. It must show `"gpu_available": true`.
3. In the project folder, create the `.env` file (replace the two `<…>` values):

**macOS and Linux**

```bash
printf 'REMOTE_INFERENCE_URL=https://<pod-id>-8000.proxy.runpod.net\nREMOTE_INFERENCE_API_KEY=<your key>\n' >> .env
```

**Windows**

```powershell
Add-Content .env 'REMOTE_INFERENCE_URL=https://<pod-id>-8000.proxy.runpod.net', 'REMOTE_INFERENCE_API_KEY=<your key>' -Encoding ascii
```

4. Run `stop`, then `start`.

If the Pod is unreachable, the demo falls back to the worker on your computer. **Terminate the Pod when you finish: it bills while it runs.** Never commit `.env`.

Note that snapshots of people are sent to the Pod when it is used.

---

## 10. Developer setup

For working on the code. The demo in section 4 runs prebuilt images, so **code changes do not appear there**; use this setup instead. Everything runs in containers.

This setup is used daily on Windows. The macOS and Linux steps follow the same files but have not been exercised there yet.

**Stop the demo first** (`stop`): both use the same ports.

### Step 1. Install the tools

Docker ([section 4, step 1](#step-1-install-docker)), plus:

| System | Git and Node.js 20 or newer |
| --- | --- |
| Windows | `winget install Git.Git OpenJS.NodeJS.LTS`, then open a new PowerShell window |
| macOS | `brew install git node` |
| Linux | `sudo apt install git`, and Node.js from <https://nodejs.org/en/download> |

On macOS, port 5000 is taken by AirPlay Receiver: turn it off in System Settings → General → AirDrop & Handoff.

### Step 2. Get the code

The same on every system:

```bash
git clone https://github.com/Pandidharan-HighOnSwift/HighOnSwift-NVR.git
```

```bash
cd HighOnSwift-NVR
```

Copy the test videos into `test-videos/` (section 4, step 4).

### Step 3. Get the model files

Models are not in git. Copy them out of the published worker image into `models/`. The same three commands on every system:

```bash
docker create --name hos-models ghcr.io/pandidharan-highonswift/highonswift-gpu-worker:demo-cpu
```

```bash
docker cp hos-models:/opt/models/. models
```

```bash
docker rm hos-models
```

### Step 4. Build the web UI

The same on every system. Repeat after every UI change:

```bash
npm --prefix web install
```

```bash
npm --prefix web run build
```

### Step 5. Build the base image and start the containers

Build the base image. The same on every system; the first build takes a long time:

```bash
docker build --target devcontainer -f docker/main/Dockerfile -t frigate-devcontainer:latest .
```

Then start the containers.

**Windows** (uses an NVIDIA GPU if one works, else the processor; `-Cpu` forces the processor)

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

```powershell
.\start.ps1
```

**macOS, and Linux without an NVIDIA GPU**

```bash
docker compose up -d
```

```bash
docker compose exec -w /workspace/frigate devcontainer make version
```

**Linux with an NVIDIA GPU**

```bash
docker compose -f docker-compose.yml -f docker-compose.override.yml -f docker-compose.gpu.yml up -d --build
```

```bash
docker compose exec -w /workspace/frigate devcontainer make version
```

### Step 6. Create the cameras

The same on every system. This adds one camera to `config/config.yml` for each video in `test-videos/`, creating the file if needed. Cameras already there are kept:

```bash
docker compose exec -w /workspace/frigate devcontainer python3 demo/cameras.py videos
```

A live camera (use your own address):

```bash
docker compose exec -w /workspace/frigate devcontainer python3 demo/cameras.py add front_door 'rtsp://USER:PASS@192.168.1.64:554/stream1'
```

### Step 7. Run the backend

The same on every system. It also serves the web UI:

```bash
docker compose exec -w /workspace/frigate devcontainer python3 -m frigate
```

Open <http://localhost:5000>. Stop the backend with Ctrl+C, and the containers with:

```bash
docker compose down
```

Next time, only steps 5 (start the containers) and 7 are needed.

### What needs a rebuild

| You changed | Do this |
| --- | --- |
| `frigate/` (Python) | Restart the backend (Ctrl+C, step 7) |
| `web/` | Step 4, then hard-refresh the browser |
| `edge-sidecars/analytics-engine/` | `docker compose build analytics-engine`, then `docker compose up -d analytics-engine` |
| `edge-sidecars/gpu-worker/` | `docker compose build gpu-worker`, then `docker compose up -d gpu-worker` |
| `nginx.conf` | `docker compose restart devcontainer` |
| `docker/main/Dockerfile` or Python requirements | The build command in step 5. With a GPU also `docker rmi -f frigate-devcontainer-gpu:latest`, then start the containers again |

### Tests

Backend tests, one module at a time. The same command works in PowerShell, macOS and Linux terminals; replace `<module>`:

```bash
docker run --rm --network none -v "${PWD}:/workspace/frigate:ro" -w /workspace/frigate --entrypoint python3 frigate-devcontainer:latest -u -m unittest -v frigate.test.<module>
```

Sidecar tests need Python 3.11 with that sidecar's `requirements.txt` and `pytest`:

```bash
pytest edge-sidecars/analytics-engine/tests
```

Type check the UI:

```bash
cd web; npx tsc --noEmit; cd ..
```

CI runs lint and unit tests: `.github/workflows/highonswift-ci.yml`.

### Publishing new demo images

After changing code, rebuild and push the images the demo downloads. This needs `docker login ghcr.io` with permission to write packages, the `models/` folder, and Docker Desktop's "containerd image store" (Settings → General). These commands are for a bash terminal (Git Bash on Windows).

```bash
R=ghcr.io/pandidharan-highonswift; P=linux/amd64,linux/arm64
docker compose exec -w /workspace/frigate devcontainer make version

# the NVR, for processors (Intel, AMD and Apple Silicon) and for NVIDIA GPUs
docker buildx build --platform $P --target frigate -f docker/main/Dockerfile -t $R/highonswift-nvr:demo --push .
docker buildx build --platform linux/amd64 --target frigate -f docker/main/Dockerfile --build-arg RUNTIME_DEPS=deps-nvidia --build-arg IMAGE_VARIANT=tensorrt -t $R/highonswift-nvr:demo-nvidia --push .

# the analytics engine
docker buildx build --platform $P -t highonswift-analytics:base edge-sidecars/analytics-engine
docker buildx build --platform $P -f edge-sidecars/analytics-engine/Dockerfile.baked --build-context models=models -t $R/highonswift-analytics:demo --push edge-sidecars/analytics-engine

# the AI worker on a processor
docker buildx build --platform $P -f edge-sidecars/gpu-worker/Dockerfile.cpu -t highonswift-gpu-worker:cpu edge-sidecars
docker buildx build --platform $P -f edge-sidecars/gpu-worker/Dockerfile.baked --build-context models=models --build-arg BASE=highonswift-gpu-worker:cpu -t $R/highonswift-gpu-worker:demo-cpu --push edge-sidecars

# the AI worker for RunPod (NVIDIA)
docker build --platform linux/amd64 -f edge-sidecars/gpu-worker/Dockerfile -t $R/highonswift-gpu-worker:l4 edge-sidecars
docker push $R/highonswift-gpu-worker:l4
docker build --platform linux/amd64 -f edge-sidecars/gpu-worker/Dockerfile.baked --build-context models=models -t $R/highonswift-gpu-worker:l4-baked edge-sidecars
docker push $R/highonswift-gpu-worker:l4-baked
```

### Production Edge Box

The Edge Box runs Linux. `docker-compose.edge.yml` documents the host setup at the top. Start with `scripts/start-edge.sh --build` (`.\start-edge.ps1` tries the same stack on Windows). The Hailo-8 also needs a compiled model file (see `config/presets/`).

### Team rules

- Work on a `feat/…`, `fix/…` or `chore/…` branch and open a pull request into `main`. Never commit to `main`.
- Timestamps in Edge payloads are ISO-8601 UTC, ending in `Z`.
- Never commit secrets, models, videos or recordings.
- `project-docs/execution_plan.md`, where present, holds the step-by-step plan.

---

## 11. What is done, what is not

### Done

| Phase | Delivered |
| --- | --- |
| 1 | Removed non-commercial components; headless production profile with two-drive storage |
| 2 | YOLOX-s with tunable score cutoff; ByteTrack tracking; standard event format |
| 3 | Sync sidecar: stores events offline and uploads over mutual TLS |
| 4 | Fleet agent: heartbeats, disk health, remote config; host provisioning script |
| 5 | Hailo-8 config presets and optional add-ons |
| 6 | Analytics engine, cross-camera Re-ID, face hidden, number plates, Intelligence page and alerts |
| 7 | GPU worker for RunPod; live camera offload; face recognition |
| 8 | 4-channel DVR simulator (`tools/dummy-dvr/`) |
| 9 | Remote object detection on the GPU worker; full sighting history |
| 10 | Face-first, body-fallback matching |
| 11 | Camera timestamp areas excluded from motion; Motion Focus |
| 12 | Search by description inside Explore; zones, zone alerts and the Zones page; both open to non-admin users |

### Not done, or needs work before selling

| Item | Detail |
| --- | --- |
| **Analytics API permissions** | Any signed-in user can call `/api/analytics/*` directly and read plates, names and logs. The admin-only pages hide them only in the UI. Enforce roles on the server |
| **Detection speed without an accelerator** | YOLOX-s on a processor keeps up with only a few frames per second, so that demo is limited to two cameras. A smaller model (YOLOX-tiny) or a remote GPU detector would lift this |
| **Demo on macOS and Linux** | The images are built for them, but the demo steps have so far been run on Windows only. Rehearse on the target computer |
| **Hardware validation** | Developed on a laptop. Not yet tested on a real N100 + Hailo-8 box |
| **Cloud side** | The edge can sync and report to a cloud. The cloud service itself is not in this repository |
| **Re-ID model licence** | The OSNet weights were trained on MSMT17, which is released for research use. Resolve before shipping |
| **Plate detector licence** | Confirm the origin and licence of `plate_detector.onnx` before shipping |
| **Camera limits for custom roles** | Enforced by the server for zones, only in the UI for search and timelines. Not tested with restricted roles |
| **Accuracy** | Re-ID and search thresholds were tuned on a few test videos. Measure them on customer footage |
| **Dependency alerts** | GitHub reports open security alerts on the repository. Triage them |

---

## 12. Troubleshooting

Where a fix says `start`, `logs` or similar, use the command for your system from [section 8](#8-everyday-commands).

| Problem | Fix |
| --- | --- |
| `Docker is not running` | Open Docker Desktop and wait for **Engine running** (Linux: `sudo systemctl start docker`) |
| **Windows:** `running scripts is disabled on this system` | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then the command again |
| **Linux:** `permission denied` on `docker.sock` | Do step 1.2 for Linux, then log out and in |
| `Could not download …`, `denied` or `unauthorized` | Check the internet connection and run `start` again. If it says `denied`, the image is private: ask the team to make it public |
| `port is already allocated` | Another program uses the port. For 8080, put `DEMO_UI_PORT=8090` in `.env`. For 8971, 8554, 8555 or 8100, quit the other program or other Docker projects |
| `no space left on device` | Free disk space, or raise the disk limit in Docker Desktop → Settings → Resources |
| **NVIDIA GPU, but `start` says it uses the processor** | This must list the GPU: `docker run --rm --gpus all debian:12-slim nvidia-smi -L`. If it fails, redo the GPU part of step 1 |
| **GPU start fails or runs out of GPU memory** | Close games and other GPU programs, or put `DEMO_HARDWARE=cpu` in `.env` |
| "No frames have been received" | Normal for the first 30 seconds. If it stays, the camera is unreachable: `logs frigate` |
| `add-camera` times out | Computer and camera must be on the same network. Check the address in [VLC](https://www.videolan.org/) (open network stream). On macOS, allow Docker under System Settings → Privacy & Security → Local Network |
| `401 Unauthorized` from a camera | Wrong user name or password |
| Camera added but live view is black | Set the camera's codec to H.264 |
| Webcam: `ffmpeg` is not recognized | Open a new terminal window after installing it |
| No number plates or names | The plate or face is too small or blurred. Move closer |
| Search finds nothing | Wait a few minutes after first start, then press the sync button next to the search bar on **Explore** |
| Pages load but no alerts or logs | `status`: all four parts must be running |
| The computer is slow or hot, or detections are missed | Plug in the charger, close other apps, reduce the cameras. **Windows:** to give Docker more memory, create `%UserProfile%\.wslconfig` with the lines `[wsl2]` and `memory=10GB`, run `wsl --shutdown`, and reopen Docker Desktop |
| Anything else | `stop`, then `start`. Still stuck: `reset` for a clean slate (deletes data) |

---

## 13. Licensing

The code is under the [MIT License](LICENSE). The Frigate name and logo are trademarks of Frigate, Inc. and are not covered by it: see [TRADEMARK.md](TRADEMARK.md).

For anything we add, only Apache-2.0, MIT or BSD components are allowed. Never add Frigate+, Jina CLIP v2, InsightFace or Ultralytics YOLO. Face recognition, Re-ID, semantic search and vision-language models belong on a cloud GPU in production, not on the Edge Box. The NVIDIA images also contain CUDA libraries, which come under NVIDIA's own licence.
