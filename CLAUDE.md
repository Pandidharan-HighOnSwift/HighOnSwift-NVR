# CLAUDE.md — HighOnSwift-NVR

## Project Context
- **Repo:** HighOnSwift-NVR (commercial fork of Frigate NVR `dev` branch, default branch `main`).
- **Architecture:** Headless Edge NVR engine (`frigate/` + `go2rtc`) + local sidecars (`edge-sidecars/sync-sidecar/`, `edge-sidecars/fleet-agent/`) feeding a Unified Cloud Portal.
- **Target Edge Stack:** Intel N100 (Quick Sync VAAPI) + Hailo-8 (`.hef`) / MemryX MX3 (`.dfp`), Apache-2.0 YOLOX-s + MIT ByteTrack, dual-drive storage (OS SSD vs. 12 TB HDD).
- **Local Dev:** Windows PowerShell + Docker (`./start.ps1`, auto-detects NVIDIA GPU or falls back to CPU).

## Strict Token & File-Scoping Rules
1. **Read ONLY** the exact 2–4 files listed in the user's prompt. Never scan the repo or open unrelated files.
2. **NEVER read** `project-docs/`, `Execution_plan.md`, `Dev_journal.md`, `README.md`, or `docs/` unless explicitly named in the prompt.
3. **NEVER read or update `Dev_journal.md`** unless the user explicitly says `"Update Dev_journal.md"`.

## Commercial Licensing Guardrails
- Allowed models/libs only: Apache 2.0, MIT, BSD.
- **NEVER add or enable** Frigate+ (`PLUS_API_KEY`), Jina CLIP v2 (CC-BY-NC-4.0), InsightFace weights (non-commercial), or Ultralytics YOLO (AGPL-3.0).
- Keep Face Recognition, Cross-Camera Re-ID, Semantic Search, and VLM summaries off the Edge box (Cloud GPU only).

## Coding, Testing & Commit Workflow
1. Work strictly within the current feature branch (never commit directly to `main`).
2. Keep edits minimal, typed, and well-scoped; use strict ISO-8601 UTC (`Z`) timestamps on all Edge payloads.
3. During a step, run **ONLY the targeted `pytest` file(s)** specified in the prompt. Run the full test suite locally **only at an end-of-phase checkpoint**, when the user asks for it (GitHub Actions CI is not set up yet).
4. After targeted tests pass, output concise manual **Verification Steps** first and **STOP**.
5. Wait for explicit user greenlight before outputting a copy-pasteable `git add` + `git commit` command. Never run `git commit` or `git push` yourself.
