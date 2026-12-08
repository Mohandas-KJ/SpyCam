
"""
SpyCam - Detection Event Manager

Processes person detections, stores event metadata in SQLite,
and tracks the configurable post-detection activity window.
"""

import logging
from threading import Lock
from time import time

from spycam.detection.detector import Detection
from spycam.storage.database import DatabaseManager
from spycam.config.settings import RecordingSettings
from spycam.utils.logger import get_logger


class DetectionEventError(Exception):
    """Raised when detection event processing fails."""


class DetectionEventManager:
    """Manages detection events and recent detection activity."""

    def __init__(
        self,
        database: DatabaseManager,
        settings: RecordingSettings,
        logger: logging.Logger | None = None,
    ) -> None:
        if settings.post_detection_seconds < 0:
            raise ValueError(
                "Post-detection duration cannot be negative."
            )

        self.database = database
        self.settings = settings
        self.logger = logger or get_logger("detection.events")

        self._last_detection_at: float | None = None
        self._lock = Lock()

    @property
    def last_detection_at(self) -> float | None:
        """Return the timestamp of the most recent person detection."""

        with self._lock:
            return self._last_detection_at

    @property
    def is_detection_active(self) -> bool:
        """Check whether the post-detection window is currently active."""

        return self.seconds_remaining() > 0

    def seconds_remaining(self) -> float:
        """Return the remaining post-detection window in seconds."""

        with self._lock:
            if self._last_detection_at is None:
                return 0.0

            elapsed = time() - self._last_detection_at

            remaining = self.settings.post_detection_seconds - elapsed

            return max(0.0, remaining)

    def process_detections(
        self,
        detections: list[Detection],
        segment_id: int | None = None,
    ) -> list[int]:
        """
        Store detected people as individual database events.

        Args:
            detections: Detection objects returned by PersonDetector.
            segment_id: Optional active recording segment ID.

        Returns:
            Database IDs of the stored detection events.
        """

        if not detections:
            return []

        event_ids: list[int] = []

        try:
            for detection in detections:
                if not 0.0 <= detection.confidence <= 1.0:
                    raise ValueError(
                        "Detection confidence must be between 0 and 1."
                    )

                event_id = self.database.add_detection_event(
                    confidence=detection.confidence,
                    detected_at=detection.detected_at,
                    segment_id=segment_id,
                    label=detection.label,
                )

                event_ids.append(event_id)

            latest_timestamp = max(
                detection.detected_at
                for detection in detections
            )

            with self._lock:
                if (
                    self._last_detection_at is None
                    or latest_timestamp > self._last_detection_at
                ):
                    self._last_detection_at = latest_timestamp

            self.logger.info(
                "Stored %s person detection event(s).",
                len(event_ids),
            )

            return event_ids

        except Exception as exc:
            raise DetectionEventError(
                f"Unable to process detection events: {exc}"
            ) from exc

    def reset(self) -> None:
        """Reset the in-memory detection activity state."""

        with self._lock:
            self._last_detection_at = None

        self.logger.info(
            "Detection activity state reset."
        )
