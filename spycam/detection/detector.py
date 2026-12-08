"""
SpyCam - Person Detection Engine & Worker

Uses YOLO to identify people in camera frames from FrameHub.
Provides PersonDetector for single-frame inference and DetectionWorker
for sample-FPS-paced background detection and event reporting.
"""

from collections.abc import Callable
from dataclasses import dataclass
import logging
from threading import Event, Lock, Thread
from time import monotonic, time
from typing import TYPE_CHECKING

import numpy as np
from ultralytics import YOLO

from spycam.camera.frames import FrameHub, FrameSubscription
from spycam.config.settings import DetectionSettings
from spycam.utils.logger import get_logger

if TYPE_CHECKING:
    from spycam.detection.events import DetectionEventManager


class DetectionError(Exception):
    """Raised when person detection fails."""


@dataclass(frozen=True)
class Detection:
    """Represents a single detected object."""

    label: str
    confidence: float
    bounding_box: tuple[int, int, int, int]
    detected_at: float


class PersonDetector:
    """Performs YOLO-based person detection on video frames."""

    PERSON_CLASS_ID = 0

    def __init__(
        self,
        settings: DetectionSettings,
        logger: logging.Logger | None = None,
    ) -> None:
        self.settings = settings
        self.logger = logger or get_logger("detector")

        self._model: YOLO | None = None

    @property
    def is_loaded(self) -> bool:
        """Check whether the YOLO model has been loaded."""
        return self._model is not None

    def load(self) -> None:
        """Load the configured YOLO model."""
        if not self.settings.enabled:
            self.logger.info("Person detection is disabled.")
            return

        if self.is_loaded:
            self.logger.warning("YOLO model is already loaded.")
            return

        try:
            self.logger.info(
                "Loading YOLO model: %s",
                self.settings.model,
            )
            self._model = YOLO(self.settings.model)
            self.logger.info("YOLO model loaded successfully.")
        except Exception as exc:
            self._model = None
            raise DetectionError(
                f"Unable to load YOLO model: {exc}"
            ) from exc

    def detect(
        self,
        frame: np.ndarray,
    ) -> list[Detection]:
        """
        Detect people in a single video frame.

        Only the COCO person class (class ID 0) is considered.
        """
        if not self.settings.enabled:
            return []

        if not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("A valid, non-empty NumPy frame is required.")

        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Expected a three-channel color image.")

        if not self.is_loaded:
            self.load()

        try:
            results = self._model.predict(
                source=frame,
                conf=self.settings.confidence,
                classes=[self.PERSON_CLASS_ID],
                verbose=False,
            )

            detections: list[Detection] = []
            detected_at = time()

            for result in results:
                if result.boxes is None:
                    continue

                for box in result.boxes:
                    class_id = int(box.cls[0].item())
                    if class_id != self.PERSON_CLASS_ID:
                        continue

                    confidence = float(box.conf[0].item())
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                    detections.append(
                        Detection(
                            label="person",
                            confidence=confidence,
                            bounding_box=(x1, y1, x2, y2),
                            detected_at=detected_at,
                        )
                    )

            self.logger.debug(
                "Person detections in frame: %s",
                len(detections),
            )
            return detections

        except Exception as exc:
            raise DetectionError(
                f"Person detection failed: {exc}"
            ) from exc

    def unload(self) -> None:
        """Release the model reference."""
        if self._model is not None:
            self._model = None
            self.logger.info("YOLO model unloaded.")


class DetectionWorker:
    """
    Consumes latest frames from FrameHub at `sample_fps` and feeds
    detections to DetectionEventManager.
    """

    def __init__(
        self,
        detector: PersonDetector,
        event_manager: "DetectionEventManager",
        frame_hub: FrameHub,
        segment_id_provider: Callable[[], int | None] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.detector = detector
        self.event_manager = event_manager
        self.frame_hub = frame_hub
        self.segment_id_provider = segment_id_provider
        self.logger = logger or get_logger("detection.worker")

        self._stop_event = Event()
        self._lock = Lock()
        self._thread: Thread | None = None
        self._subscription: FrameSubscription | None = None

        self._frames_processed = 0
        self._detections_count = 0
        self._error_count = 0
        self._last_error: str | None = None

    @property
    def is_running(self) -> bool:
        """Return True while the detection worker thread is active."""
        with self._lock:
            return (
                self._thread is not None
                and self._thread.is_alive()
                and not self._stop_event.is_set()
            )

    @property
    def frames_processed(self) -> int:
        """Return total frames analyzed by the detector."""
        with self._lock:
            return self._frames_processed

    @property
    def detections_count(self) -> int:
        """Return total person detections observed."""
        with self._lock:
            return self._detections_count

    @property
    def error_count(self) -> int:
        """Return total inference or event-processing errors encountered."""
        with self._lock:
            return self._error_count

    @property
    def last_error(self) -> str | None:
        """Return the most recent error message, if any."""
        with self._lock:
            return self._last_error

    def start(self) -> None:
        """Load the model (if enabled) and start the detection worker thread."""
        if not self.detector.settings.enabled:
            self.logger.info("DetectionWorker not started because detection is disabled.")
            return

        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise DetectionError("DetectionWorker is already running.")

        if not self.detector.is_loaded:
            self.detector.load()

        with self._lock:
            self._stop_event.clear()
            self._last_error = None
            self._subscription = self.frame_hub.subscribe(
                consumer_name="detector",
                maxsize=1,
                drop_oldest=True,
            )
            self._thread = Thread(
                target=self._detection_loop,
                name="SpyCamDetector",
                daemon=True,
            )
            self._thread.start()

        self.logger.info(
            "DetectionWorker started (sample_fps=%s).",
            self.detector.settings.sample_fps,
        )

    def stop(self, timeout: float = 5.0) -> None:
        """Stop the detection worker and release resources."""
        with self._lock:
            thread = self._thread
            subscription = self._subscription
            self._stop_event.set()

        if subscription is not None:
            subscription.unsubscribe()

        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
            if thread.is_alive():
                raise DetectionError(
                    "DetectionWorker did not stop within the specified timeout."
                )

        with self._lock:
            self._thread = None
            self._subscription = None

        self.detector.unload()
        self.logger.info("DetectionWorker stopped.")

    def _detection_loop(self) -> None:
        """Sample latest frames at configured sample_fps and run detection."""
        subscription = self._subscription
        sample_interval = 1.0 / float(self.detector.settings.sample_fps)

        try:
            while not self._stop_event.is_set() and not self.frame_hub.is_closed:
                if subscription is None:
                    break

                cycle_start = monotonic()
                item = subscription.get(timeout=0.5)
                if item is None:
                    if self.frame_hub.is_closed or subscription.is_closed:
                        break
                    continue

                _, frame = item

                try:
                    detections = self.detector.detect(frame)
                    with self._lock:
                        self._frames_processed += 1
                        self._detections_count += len(detections)

                    if detections:
                        segment_id = (
                            self.segment_id_provider()
                            if self.segment_id_provider is not None
                            else None
                        )
                        self.event_manager.process_detections(
                            detections,
                            segment_id=segment_id,
                        )
                except Exception as exc:
                    with self._lock:
                        self._error_count += 1
                        self._last_error = str(exc)
                    self.logger.error("Detection cycle failed: %s", exc)

                elapsed = monotonic() - cycle_start
                remaining = sample_interval - elapsed
                if remaining > 0:
                    self._stop_event.wait(remaining)

        finally:
            if subscription is not None:
                subscription.unsubscribe()
            self.logger.info("DetectionWorker exited.")
