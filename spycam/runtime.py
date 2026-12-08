"""
SpyCam - Central Application Runtime

Coordinates configuration, storage, database, camera capture,
FrameHub distribution, detection-triggered recording, YOLO person
detection, and authenticated local streaming with ordered startup
and idempotent Ctrl+C / SIGTERM shutdown.
"""

import json
import logging
import os
from pathlib import Path
import signal
from threading import Event, Lock, current_thread, main_thread
from time import time
from typing import Any

from spycam.camera.frames import FrameHub
from spycam.camera.manager import CameraManager, CaptureWorker
from spycam.config.settings import Settings
from spycam.detection.detector import DetectionWorker, PersonDetector
from spycam.detection.events import DetectionEventManager
from spycam.recording.recorder import RecorderError, VideoRecorder
from spycam.recording.segments import SegmentManager
from spycam.storage.database import DatabaseManager
from spycam.storage.manager import StorageManager
from spycam.streaming.credentials import WebCredentialStore
from spycam.streaming.security import StreamingSecurity
from spycam.streaming.server import StreamingServer
from spycam.utils.logger import LOGGER_NAME, get_logger, setup_logger


RUNTIME_STATE_FILENAME = "runtime.json"


class SpyCamRuntimeError(Exception):
    """Raised when SpyCam runtime initialization or execution fails."""


class SpyCamRuntime:
    """Central lifecycle controller for SpyCam."""

    def __init__(
        self,
        settings: Settings,
        allow_remote: bool = True,
        camera_manager: CameraManager | None = None,
        detector: PersonDetector | None = None,
        token: str | None = None,
        credential_store: WebCredentialStore | None = None,
    ) -> None:
        self.settings = settings
        self.allow_remote = allow_remote
        self._injected_camera = camera_manager
        self._injected_detector = detector
        self._token = token
        self._credential_store = credential_store

        self._lifecycle_lock = Lock()
        self._stop_event = Event()
        self._started = False
        self._fatal_error: str | None = None

        self.logger: logging.Logger = get_logger("runtime")
        self.storage_manager: StorageManager | None = None
        self.database: DatabaseManager | None = None
        self.frame_hub: FrameHub | None = None
        self.camera_manager: CameraManager | None = None
        self.capture_worker: CaptureWorker | None = None
        self.event_manager: DetectionEventManager | None = None
        self.segment_manager: SegmentManager | None = None
        self.recorder: VideoRecorder | None = None
        self.detector: PersonDetector | None = None
        self.detection_worker: DetectionWorker | None = None
        self.streaming_security: StreamingSecurity | None = None
        self.streaming_server: StreamingServer | None = None
        self._runtime_state_path: Path | None = None

    @property
    def is_running(self) -> bool:
        """Return True while the runtime is started and not stopping."""
        return self._started and not self._stop_event.is_set()

    @property
    def fatal_error(self) -> str | None:
        """Return any fatal runtime worker error observed during execution."""
        return self._fatal_error

    def start(self) -> None:
        """Initialize and start all enabled SpyCam components in dependency order."""
        with self._lifecycle_lock:
            if self._started:
                raise SpyCamRuntimeError("SpyCamRuntime is already started.")

            self._stop_event.clear()
            self._fatal_error = None

            try:
                # 1. Storage & logging
                self.storage_manager = StorageManager(self.settings.storage)
                self.storage_manager.initialize()
                self.storage_manager.ensure_minimum_free_space()

                setup_logger(log_dir=self.storage_manager.logs_directory)
                self.logger = get_logger("runtime")
                self.logger.info("Starting SpyCam runtime...")

                # 2. Database & startup recovery/cleanup
                db_path = self.storage_manager.base_directory / "spycam.db"
                self.database = DatabaseManager(db_path)
                recovered = self.database.fail_stale_active_segments()
                if recovered:
                    self.logger.warning(
                        "Marked %d interrupted recording segment(s) as failed.",
                        recovered,
                    )
                self.storage_manager.cleanup_old_recordings(database=self.database)

                # 3. Camera & FrameHub
                self.frame_hub = FrameHub()
                self.camera_manager = (
                    self._injected_camera
                    or CameraManager(self.settings.camera)
                )
                if not self.camera_manager.is_open:
                    self.camera_manager.open()

                self.capture_worker = CaptureWorker(
                    camera=self.camera_manager,
                    frame_hub=self.frame_hub,
                )

                # 4. Detection event manager & triggered recorder
                if self.settings.detection.enabled:
                    self.event_manager = DetectionEventManager(
                        database=self.database,
                        settings=self.settings.recording,
                        cooldown_seconds=self.settings.detection.cooldown_seconds,
                    )

                if self.settings.recording.enabled:
                    if self.event_manager is None:
                        raise SpyCamRuntimeError(
                            "DetectionEventManager is required for triggered recording."
                        )
                    self.segment_manager = SegmentManager(
                        recordings_directory=self.storage_manager.recordings_directory,
                        segment_seconds=self.settings.recording.segment_seconds,
                    )
                    self.recorder = VideoRecorder(
                        frame_hub=self.frame_hub,
                        segment_manager=self.segment_manager,
                        storage_manager=self.storage_manager,
                        database=self.database,
                        fps=self.camera_manager.actual_fps,
                        should_record=lambda: self.event_manager.is_detection_active,
                        force_landscape=self.settings.recording.force_landscape,
                    )

                # 5. Person detector & worker
                if self.settings.detection.enabled and self.event_manager is not None:
                    self.detector = (
                        self._injected_detector
                        or PersonDetector(self.settings.detection)
                    )
                    self.detection_worker = DetectionWorker(
                        detector=self.detector,
                        event_manager=self.event_manager,
                        frame_hub=self.frame_hub,
                        segment_id_provider=lambda: (
                            self.recorder.active_segment_id
                            if self.recorder is not None
                            else None
                        ),
                    )

                # 6. Streaming security & server
                if self.settings.streaming.enabled:
                    self.streaming_security = StreamingSecurity(
                        token=self._token,
                        credential_store=self._credential_store,
                    )
                    self.streaming_server = StreamingServer(
                        settings=self.settings.streaming,
                        frame_hub=self.frame_hub,
                        security=self.streaming_security,
                        allow_remote=self.allow_remote,
                        status_provider=self.get_status,
                        database=self.database,
                        recordings_directory=self.storage_manager.recordings_directory,
                    )

                # 7. Start workers and server
                if self.streaming_server is not None:
                    self.streaming_server.start()

                if self.recorder is not None:
                    self.recorder.start()

                if self.detection_worker is not None:
                    self.detection_worker.start()

                self.capture_worker.start()

                self._write_runtime_state()
                self._started = True
                self.logger.info("SpyCam runtime started successfully.")

            except Exception as exc:
                self.logger.error("SpyCam startup failed: %s", exc)
                self._shutdown_unlocked()
                if isinstance(exc, SpyCamRuntimeError):
                    raise
                raise SpyCamRuntimeError(str(exc)) from exc

    def shutdown(self) -> None:
        """Stop all workers and release resources cleanly (idempotent)."""
        with self._lifecycle_lock:
            self._shutdown_unlocked()

    def _shutdown_unlocked(self) -> None:
        self._stop_event.set()
        self._remove_runtime_state()

        if self.streaming_server is not None:
            try:
                self.streaming_server.stop()
            except Exception:
                self.logger.exception("Error stopping streaming server.")

        if self.capture_worker is not None:
            try:
                self.capture_worker.stop()
            except Exception:
                self.logger.exception("Error stopping capture worker.")

        if self.detection_worker is not None:
            try:
                self.detection_worker.stop()
            except Exception:
                self.logger.exception("Error stopping detection worker.")

        if self.recorder is not None:
            try:
                self.recorder.stop()
            except RecorderError as exc:
                self.logger.error("Recorder stopped with error: %s", exc)
            except Exception:
                self.logger.exception("Error stopping video recorder.")

        if self.frame_hub is not None:
            try:
                self.frame_hub.close()
            except Exception:
                self.logger.exception("Error closing FrameHub.")

        if self.camera_manager is not None:
            try:
                self.camera_manager.close()
            except Exception:
                self.logger.exception("Error releasing camera.")

        self._flush_logs()
        self._started = False

    def request_stop(self) -> None:
        """Signal the foreground run loop to exit cleanly."""
        self._stop_event.set()

    def run_forever(self) -> None:
        """
        Block until Ctrl+C / SIGTERM or a fatal worker failure,
        then perform clean shutdown.
        """
        if not self._started:
            self.start()

        previous_handlers: dict[int, Any] = {}
        on_main = current_thread() is main_thread()

        def _handle_signal(signum: int, _frame: Any) -> None:
            self.logger.info("Received signal %s; shutting down SpyCam.", signum)
            self.request_stop()

        if on_main:
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous_handlers[sig] = signal.signal(sig, _handle_signal)

        try:
            while not self._stop_event.is_set():
                if self._check_fatal_worker_errors():
                    break
                self._stop_event.wait(0.5)
        finally:
            if on_main:
                for sig, handler in previous_handlers.items():
                    signal.signal(sig, handler)
            self.shutdown()

    def _check_fatal_worker_errors(self) -> bool:
        """Detect unexpected background worker death."""
        if (
            self.capture_worker is not None
            and not self.capture_worker.is_running
            and self.capture_worker.last_error
        ):
            self._fatal_error = f"Capture error: {self.capture_worker.last_error}"
            self.logger.error(self._fatal_error)
            return True

        if (
            self.recorder is not None
            and not self.recorder.is_recording
            and self.recorder.last_error
        ):
            self._fatal_error = f"Recorder error: {self.recorder.last_error}"
            self.logger.error(self._fatal_error)
            return True

        if (
            self.streaming_server is not None
            and self.settings.streaming.enabled
            and not self.streaming_server.is_running
            and self.streaming_server.last_error
        ):
            self._fatal_error = f"Streaming error: {self.streaming_server.last_error}"
            self.logger.error(self._fatal_error)
            return True

        return False

    def get_status(self) -> dict[str, Any]:
        """Return safe, non-secret runtime status for /health and diagnostics."""
        return {
            "camera_open": (
                self.camera_manager.is_open if self.camera_manager else False
            ),
            "capture_running": (
                self.capture_worker.is_running if self.capture_worker else False
            ),
            "frames_captured": (
                self.capture_worker.frames_captured if self.capture_worker else 0
            ),
            "recording_enabled": self.settings.recording.enabled,
            "recording_active": (
                self.recorder.is_segment_active if self.recorder else False
            ),
            "active_segment_id": (
                self.recorder.active_segment_id if self.recorder else None
            ),
            "detection_enabled": self.settings.detection.enabled,
            "detection_window_active": (
                self.event_manager.is_detection_active if self.event_manager else False
            ),
            "detection_seconds_remaining": round(
                self.event_manager.seconds_remaining() if self.event_manager else 0.0,
                1,
            ),
            "streaming_enabled": self.settings.streaming.enabled,
            "streaming_running": (
                self.streaming_server.is_running if self.streaming_server else False
            ),
        }

    def _write_runtime_state(self) -> None:
        if self.storage_manager is None:
            return
        state_path = self.storage_manager.base_directory / RUNTIME_STATE_FILENAME
        payload = {
            "pid": os.getpid(),
            "started_at": time(),
            "streaming_enabled": self.settings.streaming.enabled,
            "streaming_host": self.settings.streaming.host,
            "streaming_port": self.settings.streaming.port,
            "recording_enabled": self.settings.recording.enabled,
            "detection_enabled": self.settings.detection.enabled,
        }
        state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self._runtime_state_path = state_path

    def _remove_runtime_state(self) -> None:
        if self._runtime_state_path is not None:
            try:
                self._runtime_state_path.unlink(missing_ok=True)
            except OSError:
                pass
            self._runtime_state_path = None

    @staticmethod
    def _flush_logs() -> None:
        root_logger = logging.getLogger(LOGGER_NAME)
        for handler in root_logger.handlers:
            try:
                handler.flush()
            except Exception:
                pass
