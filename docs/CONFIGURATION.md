# SpyCam Configuration Reference

Configuration is validated by Pydantic (`spycam/config/settings.py`) with `extra="forbid"`. Unknown or legacy keys raise a validation error rather than being silently ignored.

## Resolution Order

1. Explicit path via `--config PATH` / `load_settings(path)` (raises `FileNotFoundError` if missing)
2. `./config.yaml` in the current working directory
3. Repository `config.yaml` fallback
4. Built-in `Settings()` defaults

## Sections

### `camera`
- `device` (`int >= 0`, default `0`): V4L2 camera index.
- `resolution` (`"WIDTHxHEIGHT"`, default `"1280x720"`): Requested capture dimensions.
- `fps` (`1..120`, default `30`): Requested capture frame rate. `VideoRecorder` uses the camera's negotiated `actual_fps`.

### `detection`
- `enabled` (`bool`, default `true`): Enables YOLO person detection. Must be `true` if `recording.enabled` is `true`.
- `model` (`str`, default `"yolov8n.pt"`): YOLO model name or local `.pt` path.
- `confidence` (`0.0..1.0`, default `0.65`): Minimum detection confidence threshold.
- `sample_fps` (`1..30`, default `5`): Maximum frames per second analyzed by `DetectionWorker`.
- `cooldown_seconds` (`float >= 0.0`, default `5.0`): Minimum interval between SQLite event inserts for ongoing detections (does not delay recording timer refreshes).

### `recording`
- `enabled` (`bool`, default `true`): Enables detection-triggered MP4 recording.
- `segment_seconds` (`int >= 1`, default `900`): Maximum duration of a single MP4 segment before rotation.
- `post_detection_seconds` (`int >= 0`, default `180`): Seconds to keep recording after the most recent person detection.

### `storage`
- `directory` (`Path`, default `"~/SpyCam"`): Base directory for `recordings/`, `logs/`, `spycam.db`, and `runtime.json`.
- `retention_days` (`int >= 0`, default `30`): Age threshold for deleting expired `spycam_*.mp4` files (`0` disables cleanup).
- `minimum_free_space_gb` (`float >= 0.0`, default `2.0`): Minimum free disk space required before and during recording.

### `streaming`
- `enabled` (`bool`, default `true`): Enables the FastAPI/Uvicorn streaming server.
- `host` (`str`, default `"127.0.0.1"`): Bind address. Non-loopback addresses require explicit `--allow-remote` / `allow_remote=True`.
- `port` (`1024..65535`, default `8080`): HTTP listening port.
