
"""
SpyCam - Camera Manager

Handles webcam initialization, configuration,
frame acquisition, and safe resource cleanup.
"""

import logging
from threading import Lock

import cv2

from spycam.config.settings import CameraSettings
from spycam.utils.logger import get_logger


class CameraError(Exception):
    """Raised when a camera operation fails."""


class CameraManager:
    """Manages a single webcam device."""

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

    @property
    def is_open(self) -> bool:
        """Check whether the camera is initialized."""
        return (
            self._capture is not None
            and self._capture.isOpened()
        )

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
                    f"Unable to open camera device "
                    f"{self.settings.device}."
                )

            capture.set(
                cv2.CAP_PROP_FRAME_WIDTH,
                self._width,
            )

            capture.set(
                cv2.CAP_PROP_FRAME_HEIGHT,
                self._height,
            )

            capture.set(
                cv2.CAP_PROP_FPS,
                self.settings.fps,
            )

            self._capture = capture

            actual_width = int(
                capture.get(cv2.CAP_PROP_FRAME_WIDTH)
            )

            actual_height = int(
                capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
            )

            actual_fps = capture.get(cv2.CAP_PROP_FPS)

            self.logger.info(
                "Camera initialized: %sx%s @ %.2f FPS",
                actual_width,
                actual_height,
                actual_fps,
            )

    def read(self):
        """
        Capture and return the next video frame.

        Returns:
            tuple[bool, numpy.ndarray]:
                Success status and captured frame.
        """

        with self._lock:
            if not self.is_open:
                raise CameraError(
                    "Camera is not initialized. Call open() first."
                )

            success, frame = self._capture.read()

            if not success or frame is None:
                self.logger.warning(
                    "Failed to capture camera frame."
                )

                return False, None

            return True, frame

    def close(self) -> None:
        """Release webcam resources safely."""

        with self._lock:
            if self._capture is not None:
                self._capture.release()
                self._capture = None

                self.logger.info(
                    "Camera resources released."
                )

    def __enter__(self):
        """Support context manager usage."""
        self.open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """Ensure camera resources are released."""
        self.close()
        return False
