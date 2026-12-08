# SpyCam Testing Guide

## Offline Test Suite

All core unit, integration, and end-to-end pipeline tests use synthetic frames, mocked cameras, and mocked YOLO inference so they run offline without webcam hardware or internet access:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

*(Compatible with `pytest` when installed via `pip install -e ".[dev]"`.)*

### Test Modules

- `tests/test_config.py`: Config validation, removed-field rejection, CWD resolution, cross-section rules.
- `tests/test_database.py`: SQLite initialization, bounding-box persistence, legacy schema migration.
- `tests/test_frames.py`: Ordered recorder delivery, overflow error signaling, latest-frame drops, concurrency, shutdown.
- `tests/test_camera.py`: Mocked `VideoCapture` open failure, `CaptureWorker` publishing, consecutive-failure stop, camera release.
- `tests/test_storage.py`: Disk-space enforcement and safe `spycam_*.mp4` retention cleanup + DB sync.
- `tests/test_recording.py`: Idle vs triggered recording, playable MP4 verification (`cv2.VideoCapture`), rotation, overflow failure marking.
- `tests/test_events.py`: `post_detection_seconds` window refresh, `cooldown_seconds` SQLite throttling, validation.
- `tests/test_detection.py`: COCO `person` filtering, load failure handling, `DetectionWorker` loop.
- `tests/test_security.py`: Token length checks, `503` unconfigured, `401` invalid/missing, `200` valid Bearer token.
- `tests/test_streaming.py`: Remote-bind guard, `/health`, authenticated MJPEG `/stream`, clean background server stop.
- `tests/test_runtime.py`: Full end-to-end runtime lifecycle, window expiration back to idle, disabled-feature modes, startup rollback.
- `tests/test_cli.py`: `version`, `status`, `camera`, `events`, `recordings`, and missing-config errors.

## Linux Webcam Hardware Test

To validate against a real `/dev/video0` webcam (offline, with mocked YOLO weights):

```bash
SPYCAM_HARDWARE_TEST=1 .venv/bin/python -m unittest tests.test_hardware -v
```

You can also probe the physical camera directly via CLI:

```bash
spycam camera
```
