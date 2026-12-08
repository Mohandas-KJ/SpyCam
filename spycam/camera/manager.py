"""
SpyCam - Camera Manager & Capture Worker

Handles webcam initialization, configuration, single-owner
frame acquisition into FrameHub, and safe resource cleanup.
"""

import logging
import math
from threading import Event, Lock, Thread
from time import time

import cv2
import numpy as np

from spycam.camera.frames import FrameHub, FrameHubError
from spycam.config.settings import CameraSettings
from spycam.utils.logger import get_logger


class CameraError(Exception):
    """Raised when a camera operation fails."""


class CameraManager:
    """Manages a single physical webcam device."""

    def __init__(
        self,
        settings: CameraSettings,
        logger: logging.Logger | None = None,
    ) -> None:
        self.settings = settings
        self.logger = logger or get_logger("camera")

        self._capture: cv2.VideoCapture | None = None
        self._lock = Lock()

        self._width, self._height = map(
            int,
            settings.resolution.split("x"),
        )
        self._actual_width = self._width
        self._actual_height = self._height
        self._actual_fps: float = float(settings.fps)

    _ROTATION_CODES = {
        90: cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }

    @property
    def is_open(self) -> bool:
        """Check whether the camera is initialized."""
        return (
            self._capture is not None
            and self._capture.isOpened()
        )

    @property
    def actual_resolution(self) -> tuple[int, int]:
        """Return the negotiated (width, height) after configured rotation."""
        if self.settings.rotate in (90, 270):
            return self._actual_height, self._actual_width
        return self._actual_width, self._actual_height

    @property
    def actual_fps(self) -> float:
        """Return the negotiated camera FPS or configured fallback."""
        return self._actual_fps

    def open(self) -> None:
        """Initialize and configure the webcam."""
        with self._lock:
            if self.is_open:
                self.logger.warning("Camera is already running.")
                return

            self.logger.info(
                "Initializing camera device %s",
                self.settings.device,
            )

            capture = cv2.VideoCapture(
                self.settings.device,
                cv2.CAP_V4L2,
            )

            if not capture.isOpened():
                capture.release()
                raise CameraError(
                    f"Unable to open camera device {self.settings.device}."
                )

            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
            capture.set(cv2.CAP_PROP_FPS, self.settings.fps)

            self._capture = capture

            raw_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            raw_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            raw_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)

            self._actual_width = raw_width if raw_width > 0 else self._width
            self._actual_height = raw_height if raw_height > 0 else self._height
            self._actual_fps = (
                raw_fps
                if (not math.isnan(raw_fps) and raw_fps > 0.0)
                else float(self.settings.fps)
            )

            self.logger.info(
                "Camera initialized: %sx%s @ %.2f FPS (rotate=%s)",
                self.actual_resolution[0],
                self.actual_resolution[1],
                self._actual_fps,
                self.settings.rotate,
            )

    def read(self) -> tuple[bool, np.ndarray | None]:
        """
        Capture and return the next video frame, applying configured rotation.

        Returns:
            tuple[bool, numpy.ndarray | None]: Success status and captured frame.
        """
        with self._lock:
            if not self.is_open:
                raise CameraError(
                    "Camera is not initialized. Call open() first."
                )

            success, frame = self._capture.read()

            if not success or frame is None:
                self.logger.warning("Failed to capture camera frame.")
                return False, None

            rotation_code = self._ROTATION_CODES.get(self.settings.rotate)
            if rotation_code is not None:
                frame = cv2.rotate(frame, rotation_code)

            return True, frame

    def close(self) -> None:
        """Release webcam resources safely."""
        with self._lock:
            if self._capture is not None:
                self._capture.release()
                self._capture = None
                self.logger.info("Camera resources released.")

    def __enter__(self) -> "CameraManager":
        self.open()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        self.close()
        return False


class CaptureWorker:
    """
    Single-owner capture worker that reads from CameraManager
    and publishes frames into FrameHub.
    """

    def __init__(
        self,
        camera: CameraManager,
        frame_hub: FrameHub,
        max_consecutive_failures: int = 10,
        retry_delay: float = 0.05,
        logger: logging.Logger | None = None,
    ) -> None:
        if max_consecutive_failures < 1:
            raise ValueError("max_consecutive_failures must be at least 1.")
        if retry_delay < 0:
            raise ValueError("retry_delay cannot be negative.")

        self.camera = camera
        self.frame_hub = frame_hub
        self.max_consecutive_failures = max_consecutive_failures
        self.retry_delay = retry_delay
        self.logger = logger or get_logger("camera.worker")

        self._stop_event = Event()
        self._lock = Lock()
        self._thread: Thread | None = None

        self._frames_captured = 0
        self._read_failures = 0
        self._consecutive_failures = 0
        self._last_frame_at: float | None = None
        self._last_error: str | None = None

    @property
    def is_running(self) -> bool:
        """Return True while the capture worker thread is active."""
        with self._lock:
            return (
                self._thread is not None
                and self._thread.is_alive()
                and not self._stop_event.is_set()
            )

    @property
    def last_error(self) -> str | None:
        """Return the last fatal capture error, if any."""
        with self._lock:
            return self._last_error

    @property
    def frames_captured(self) -> int:
        """Return total frames successfully captured."""
        with self._lock:
            return self._frames_captured

    @property
    def read_failures(self) -> int:
        """Return total failed frame reads."""
        with self._lock:
            return self._read_failures

    def stats(self) -> dict[str, int | float | str | bool | None]:
        """Return a thread-safe snapshot of capture statistics."""
        with self._lock:
            return {
                "running": (
                    self._thread is not None
                    and self._thread.is_alive()
                    and not self._stop_event.is_set()
                ),
                "frames_captured": self._frames_captured,
                "read_failures": self._read_failures,
                "consecutive_failures": self._consecutive_failures,
                "last_frame_at": self._last_frame_at,
                "last_error": self._last_error,
            }

    def start(self) -> None:
        """Open the camera if needed and start the capture loop thread."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise CameraError("CaptureWorker is already running.")

            if self.frame_hub.is_closed:
                raise CameraError("Cannot start CaptureWorker with a closed FrameHub.")

            self._stop_event.clear()
            self._last_error = None
            self._consecutive_failures = 0

        try:
            if not self.camera.is_open:
                self.camera.open()
        except Exception as exc:
            self.camera.close()
            with self._lock:
                self._last_error = str(exc)
            raise

        with self._lock:
            self._thread = Thread(
                target=self._capture_loop,
                name="SpyCamCapture",
                daemon=True,
            )
            self._thread.start()

        self.logger.info("Camera capture worker started.")

    def stop(self, timeout: float = 5.0) -> None:
        """Signal the capture worker to stop, wait for exit, and release camera."""
        with self._lock:
            thread = self._thread
            self._stop_event.set()

        try:
            if thread is not None and thread.is_alive():
                thread.join(timeout=timeout)
                if thread.is_alive():
                    raise CameraError(
                        "CaptureWorker did not stop within the specified timeout."
                    )
        finally:
            self.camera.close()
            with self._lock:
                self._thread = None

        self.logger.info("Camera capture worker stopped.")

    def _capture_loop(self) -> None:
        """Continuously read frames from CameraManager and publish to FrameHub."""
        try:
            while not self._stop_event.is_set() and not self.frame_hub.is_closed:
                try:
                    success, frame = self.camera.read()
                except CameraError as exc:
                    self._record_failure(str(exc))
                    if self._should_abort():
                        break
                    self._stop_event.wait(self.retry_delay)
                    continue

                if not success or frame is None:
                    self._record_failure("Camera failed to read a frame.")
                    if self._should_abort():
                        break
                    self._stop_event.wait(self.retry_delay)
                    continue

                try:
                    self.frame_hub.publish(frame)
                except FrameHubError:
                    self.logger.info(
                        "Stopping capture loop because FrameHub is closed."
                    )
                    break

                with self._lock:
                    self._frames_captured += 1
                    self._consecutive_failures = 0
                    self._last_frame_at = time()

        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
            self.logger.exception("CaptureWorker encountered an unexpected error.")
        finally:
            self.camera.close()
            self.logger.info("CaptureWorker exited.")

    def _record_failure(self, message: str) -> None:
        with self._lock:
            self._read_failures += 1
            self._consecutive_failures += 1
            if self._consecutive_failures >= self.max_consecutive_failures:
                self._last_error = (
                    f"{message} (exceeded {self.max_consecutive_failures} consecutive failures)"
                )

    def _should_abort(self) -> bool:
        with self._lock:
            if self._consecutive_failures >= self.max_consecutive_failures:
                self.logger.error(
                    "CaptureWorker stopping after %d consecutive camera read failures.",
                    self._consecutive_failures,
                )
                return True
            return False

    def __enter__(self) -> "CaptureWorker":
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        self.stop()
        return False
