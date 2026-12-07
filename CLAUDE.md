# CLAUDE.md — HighOnSwift-NVR

## Project
Commercial headless Edge NVR fork of Frigate (`dev` branch, default branch `main`).
Apache-2.0 YOLOX-s detection + MIT ByteTrack association.
Target edge: Intel N100 (VAAPI) + Hailo-8 / MemryX MX3.
Local dev: Windows PowerShell + Docker (`./start.ps1`).

## Strict Rules
1. Read ONLY the files listed in the prompt. Never scan the repo.
2. NEVER read `project-docs/`, `Dev_journal.md`, or `docs/` unless named.
3. NEVER update `Dev_journal.md` unless explicitly told.
4. Run ONLY the targeted `pytest` file(s) from the prompt.
5. After tests pass, output manual **Verification Steps** first and **STOP**.
6. Wait for explicit user greenlight before giving `git add`+`git commit`.
7. Never run `git commit` or `git push` yourself.
8. Work on the current feature branch; never commit to `main`.

## Licensing
Allowed: Apache-2.0, MIT, BSD only.
NEVER add: Frigate+ (`PLUS_API_KEY`), Jina CLIP v2, InsightFace, Ultralytics YOLO.
Keep Face Recognition, Re-ID, Semantic Search, VLM off Edge (Cloud GPU only).

## Testing
- Python 3.11 (`pyproject.toml` target).
- Full suite only at end-of-phase checkpoint or when user asks.
- CI: `.github/workflows/highonswift-ci.yml` (lint + unit-tests).

## Coding
- Minimal, typed, well-scoped edits.
- Strict ISO-8601 UTC (`Z`) timestamps on all Edge payloads.
- Keep edits within the files listed in the prompt.

## Docker Test Command
```
docker run --rm --network none \
  -v "${PWD}:/workspace/frigate:ro" -w /workspace/frigate \
  --entrypoint python3 frigate-devcontainer:latest \
  -u -m unittest -v frigate.test.<module>
```
