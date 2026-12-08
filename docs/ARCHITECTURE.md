# SpyCam Architecture

SpyCam enforces a **single-owner camera pipeline** coordinated by `SpyCamRuntime` (`spycam/runtime.py`).

## Data Flow

```text
               PHYSICAL WEBCAM (/dev/video*)
                           |
                           v
                     CameraManager
                           |
                           v
                     CaptureWorker
                           |
                           v
                       FrameHub
          +----------------+----------------+
          |                |                |
          v                v                v
   DetectionWorker   VideoRecorder    StreamingRoutes
   (maxsize=1,       (drop_oldest=    (per-client maxsize=1,
    drop_oldest=      False; raises    drop_oldest=True)
    True)             overflow error)
          |                |                |
          v                v                v
 DetectionEventManager   MP4 + SQLite   FastAPI /stream
  (180s window +         (segments)     (Bearer Auth)
   DB cooldown)
```

## Components

- **`spycam/camera/manager.py` (`CameraManager`, `CaptureWorker`):** Opens V4L2 camera device once, reads negotiated resolution and FPS (`actual_fps`), publishes frames into `FrameHub`, and releases the camera on exit or repeated read failures.
- **`spycam/camera/frames.py` (`FrameHub`, `FrameSubscription`):** Thread-safe hub supporting bounded non-dropping queues for recording (`FrameQueueOverflowError` on saturation) and bounded latest-frame queues for detection and streaming.
- **`spycam/detection/detector.py` (`PersonDetector`, `DetectionWorker`):** Runs YOLOv8 inference at `sample_fps`, filtering COCO class `0` (`person`).
- **`spycam/detection/events.py` (`DetectionEventManager`):** Refreshes the monotonic `post_detection_seconds` (`180`s) activity window on every detection while throttling duplicate SQLite writes using `cooldown_seconds`.
- **`spycam/recording/recorder.py` & `segments.py` (`VideoRecorder`, `SegmentManager`):** Stays idle when `is_detection_active` is `False`, opens local-timestamped `spycam_*.mp4` segments using the camera's `actual_fps` (preferring FFmpeg `libvpx-vp9` faststart MP4s for VLC/browser/system-player compatibility, with `libx264`/`libopenh264`/`mp4v` fallback), rotates at `segment_seconds`, checks disk space, enforces `force_landscape`, and never marks zero-byte/zero-frame or failed segments as `completed`.
- **`spycam/streaming/` (`StreamingSecurity`, `StreamingRoutes`, `StreamingServer`):** Serves `/health` and Bearer-authenticated `/stream` via `uvicorn.Server` on a managed background thread.
- **`spycam/runtime.py` (`SpyCamRuntime`):** Executes ordered startup with rollback on failure, monitors worker health, writes `runtime.json`, and performs idempotent shutdown on `SIGINT`/`SIGTERM`.
