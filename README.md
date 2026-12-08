# SpyCam

<p align="center">
  <img src="assets/banner.png" alt="SpyCam Icon">
</p>

### See. Detect. Record. Stay in Control.

**SpyCam** is a Linux webcam monitoring application combining single-owner camera capture, AI person detection (YOLOv8), detection-triggered MP4 recording, SQLite metadata persistence, and authenticated local MJPEG streaming.

> **Version:** `0.1.0` — Integrated, tested, and ready for local Linux usage.

---

## Key Features

| Feature | Behavior |
|---|---|
| **Single-Owner Capture** | `CaptureWorker` opens `/dev/video*` once via `CameraManager` (with configurable `rotate: 0/90/180/270`) and publishes frames to `FrameHub`. |
| **Shared Frame Pipeline** | `FrameHub` provides ordered non-dropping queues for recording and latest-frame (`maxsize=1`) queues for detection and streaming. |
| **Detection-Triggered Recording** | Recording stays idle until a person is detected, then records segmented `.mp4` files for `post_detection_seconds` (`180`s default), extending on new detections and rotating at `segment_seconds` (`900`s). |
| **YOLO Person Detection** | `DetectionWorker` samples frames at `sample_fps` (`5` FPS), detects COCO `person` (class `0`), and throttles duplicate SQLite writes with `cooldown_seconds`. |
| **SQLite Metadata & Retention** | Stores recording segments (`recording`, `completed`, `failed`) and detection events (timestamp, confidence, bounding box, `segment_id`), with safe retention cleanup of `spycam_*.mp4` files. |
| **Authenticated Web UI & Streaming** | FastAPI + Uvicorn serves a password-protected web interface (`/`), `/stream` (MJPEG), and `/health` on `0.0.0.0:8080`, verified against the Linux credential store (`sudo spycam web config`) or `SPYCAM_ACCESS_TOKEN`. |
| **Foreground CLI** | `spycam start`, `spycam web config`, `spycam status`, `spycam camera`, `spycam events`, `spycam recordings`, and `spycam version`. |

---

## Supported Environment

- Linux with Video4Linux2 (`/dev/video*`) webcam support
- Python `>=3.10`
- Local YOLO weights (e.g. `yolov8n.pt`, downloaded on first run when online or provided locally via `detection.model`)

---

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Verify installation from any directory:

```bash
spycam --help
spycam version
```

---

## Configuration

SpyCam loads `./config.yaml` from the current working directory if present, falls back to the repository `config.yaml`, or accepts `--config /path/to/config.yaml`.

Default [config.yaml](config.yaml):

```yaml
camera:
  device: 0
  resolution: "1280x720"
  fps: 30
  rotate: 0

detection:
  enabled: true
  model: "yolov8n.pt"
  confidence: 0.65
  sample_fps: 5
  cooldown_seconds: 5.0

recording:
  enabled: true
  segment_seconds: 900
  post_detection_seconds: 180
  force_landscape: true

storage:
  directory: "~/SpyCam"
  retention_days: 30
  minimum_free_space_gb: 2.0

streaming:
  enabled: true
  host: "0.0.0.0"
  port: 8080
```

See [docs/CONFIGURATION.md](docs/CONFIGURATION.md) for all validation rules.

---

## Quick Start

1. **Configure the web interface password (run with `sudo`):**

```bash
sudo .venv/bin/spycam web config
```

*(Alternatively, for headless API Bearer access, export a >=32-char `SPYCAM_ACCESS_TOKEN`.)*

2. **Test webcam access:**

```bash
spycam camera
```

3. **Start SpyCam in the foreground** (press `Ctrl+C` to stop cleanly):

```bash
spycam start
```

Open `http://<host-ip>:8080/` in your browser and sign in with the password configured in step 1.

4. **Inspect status, recordings, and detection events** (in another terminal):

```bash
spycam status
spycam recordings --limit 10
spycam events --limit 20
```

5. **Connect to the authenticated live MJPEG stream:**

```bash
curl -N -H "Authorization: Bearer $SPYCAM_ACCESS_TOKEN" http://127.0.0.1:8080/stream > /dev/null
```

Recordings are saved under `~/SpyCam/recordings/spycam_*.mp4`, logs under `~/SpyCam/logs/spycam.log`, and metadata in `~/SpyCam/spycam.db`.

---

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Configuration Reference](docs/CONFIGURATION.md)
- [Security Guide](docs/SECURITY.md)
- [Testing Guide](docs/TESTING.md)

---

## Known Limitations

- **CPU/Codec performance:** Recordings prefer FFmpeg VP9 (`libvpx-vp9`, falling back to `libx264` / `libopenh264` / OpenCV `mp4v`) with `-movflags +faststart` for universal playback in VLC, GNOME Videos, and web browsers; high resolutions/FPS increase CPU load depending on hardware.
- **No built-in TLS or daemon mode:** `spycam start` runs in the foreground; remote streaming (`--allow-remote`) must only be used behind a TLS reverse proxy or VPN with firewall rules.
- **No live webcam auto-reconnect:** If the physical camera disconnects persistently (`>10` consecutive read failures), `CaptureWorker` stops cleanly and shuts down SpyCam rather than looping indefinitely.
- **YOLO model weights:** `yolov8n.pt` is not bundled in the repository and requires a local weight file or network download on first Ultralytics load.

---

## License

MIT License — see [LICENSE](LICENSE).
