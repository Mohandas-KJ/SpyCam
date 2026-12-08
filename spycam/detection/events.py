"""
SpyCam - Detection Event Manager

Processes person detections, stores event metadata in SQLite with
duplicate-write cooldown throttling, and maintains the configurable
post-detection recording window.
"""

import logging
from threading import Lock
from time import monotonic, time

from spycam.config.settings import RecordingSettings
from spycam.detection.detector import Detection
from spycam.storage.database import DatabaseManager
from spycam.utils.logger import get_logger


class DetectionEventError(Exception):
    """Raised when detection event processing fails."""


class DetectionEventManager:
    """Manages detection events and the post-detection recording window."""

    def __init__(
        self,
        database: DatabaseManager,
        settings: RecordingSettings,
        cooldown_seconds: float = 5.0,
        logger: logging.Logger | None = None,
    ) -> None:
        if settings.post_detection_seconds < 0:
            raise ValueError(
                "Post-detection duration cannot be negative."
            )
        if cooldown_seconds < 0:
            raise ValueError(
                "Detection cooldown duration cannot be negative."
            )

        self.database = database
        self.settings = settings
        self.cooldown_seconds = float(cooldown_seconds)
        self.logger = logger or get_logger("detection.events")

        self._last_detection_at: float | None = None
        self._last_detection_monotonic: float | None = None
        self._last_event_logged_monotonic: float | None = None
        self._lock = Lock()

    @property
    def last_detection_at(self) -> float | None:
        """Return the wall-clock timestamp of the most recent person detection."""
        with self._lock:
            return self._last_detection_at

    @property
    def is_detection_active(self) -> bool:
        """Check whether the post-detection recording window is currently active."""
        return self.seconds_remaining() > 0

    def seconds_remaining(self) -> float:
        """Return the remaining post-detection window in seconds."""
        with self._lock:
            if self._last_detection_monotonic is None:
                return 0.0

            elapsed = monotonic() - self._last_detection_monotonic
            remaining = self.settings.post_detection_seconds - elapsed
            return max(0.0, remaining)

    def process_detections(
        self,
        detections: list[Detection],
        segment_id: int | None = None,
    ) -> list[int]:
        """
        Refresh the post-detection window and store events subject to cooldown.

        Every non-empty detection batch refreshes the post-detection recording
        window. Database writes are throttled by `cooldown_seconds` so continuous
        presence does not flood SQLite with duplicate rows.

        Returns:
            Database IDs of stored detection events (empty if suppressed by cooldown).
        """
        if not detections:
            return []

        for detection in detections:
            if not 0.0 <= detection.confidence <= 1.0:
                raise DetectionEventError(
                    "Detection confidence must be between 0 and 1."
                )

        now_mono = monotonic()
        latest_timestamp = max(d.detected_at for d in detections)

        with self._lock:
            if (
                self._last_detection_at is None
                or latest_timestamp > self._last_detection_at
            ):
                self._last_detection_at = latest_timestamp

            self._last_detection_monotonic = now_mono

            in_cooldown = (
                self.cooldown_seconds > 0
                and self._last_event_logged_monotonic is not None
                and (now_mono - self._last_event_logged_monotonic)
                < self.cooldown_seconds
            )
            if in_cooldown:
                self.logger.debug(
                    "Detection window refreshed; SQLite logging in cooldown."
                )
                return []

        event_ids: list[int] = []

        try:
            for detection in detections:
                event_id = self.database.add_detection_event(
                    confidence=detection.confidence,
                    detected_at=detection.detected_at,
                    segment_id=segment_id,
                    label=detection.label,
                    bounding_box=detection.bounding_box,
                )
                event_ids.append(event_id)

            with self._lock:
                self._last_event_logged_monotonic = now_mono

            self.logger.info(
                "Stored %s person detection event(s) (segment_id=%s).",
                len(event_ids),
                segment_id,
            )
            return event_ids

        except Exception as exc:
            raise DetectionEventError(
                f"Unable to process detection events: {exc}"
            ) from exc

    def reset(self) -> None:
        """Reset the in-memory detection activity and cooldown state."""
        with self._lock:
            self._last_detection_at = None
            self._last_detection_monotonic = None
            self._last_event_logged_monotonic = None

        self.logger.info("Detection activity state reset.")
