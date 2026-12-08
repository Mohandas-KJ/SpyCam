
"""
SpyCam - Recording Segment Manager

Manages recording segment lifecycles, filenames,
and automatic 15-minute segment rotation.
"""

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from time import monotonic, time

from spycam.utils.logger import get_logger


class SegmentError(Exception):
    """Raised when a recording segment operation fails."""


@dataclass
class RecordingSegment:
    """Metadata describing an individual recording segment."""

    file_path: Path
    start_time: float
    end_time: float | None = None

    @property
    def duration(self) -> float:
        """Return the segment duration in seconds."""

        end = self.end_time if self.end_time is not None else time()
        return max(0.0, end - self.start_time)


class SegmentManager:
    """Creates and manages time-based recording segments."""

    def __init__(
        self,
        recordings_directory: Path | str,
        segment_seconds: int = 900,
        logger: logging.Logger | None = None,
    ) -> None:
        if segment_seconds < 1:
            raise ValueError("Segment duration must be positive.")

        self.recordings_directory = Path(
            recordings_directory
        ).expanduser()

        self.segment_seconds = segment_seconds
        self.logger = logger or get_logger("segments")

        self._current_segment: RecordingSegment | None = None
        self._segment_started_monotonic: float | None = None
        self._lock = Lock()

    @property
    def current_segment(self) -> RecordingSegment | None:
        """Return the currently active segment, if any."""

        with self._lock:
            return self._current_segment

    @property
    def is_active(self) -> bool:
        """Check whether a segment is currently active."""

        with self._lock:
            return self._current_segment is not None

    def start_segment(self) -> RecordingSegment:
        """
        Create metadata for a new MP4 recording segment.

        The video file itself is created by the recorder.
        """

        with self._lock:
            if self._current_segment is not None:
                raise SegmentError(
                    "A recording segment is already active."
                )

            try:
                self.recordings_directory.mkdir(
                    parents=True,
                    exist_ok=True,
                )

            except OSError as exc:
                raise SegmentError(
                    f"Unable to create recording directory: {exc}"
                ) from exc

            start_timestamp = time()

            filename_timestamp = (
                datetime.fromtimestamp(start_timestamp)
                .astimezone()
                .strftime("%Y%m%d_%H%M%S_%f")
            )

            file_path = (
                self.recordings_directory
                / f"spycam_{filename_timestamp}.mp4"
            )

            if file_path.exists():
                raise SegmentError(
                    f"Recording filename already exists: {file_path}"
                )

            segment = RecordingSegment(
                file_path=file_path,
                start_time=start_timestamp,
            )

            self._current_segment = segment
            self._segment_started_monotonic = monotonic()

            self.logger.info(
                "Recording segment started: %s",
                file_path,
            )

            return segment

    def should_rotate(self) -> bool:
        """
        Determine whether the active segment has reached its duration.

        Uses a monotonic clock so system clock adjustments
        do not affect segment rotation.
        """

        with self._lock:
            if (
                self._current_segment is None
                or self._segment_started_monotonic is None
            ):
                return False

            elapsed = monotonic() - self._segment_started_monotonic

            return elapsed >= self.segment_seconds

    def finish_segment(self) -> RecordingSegment:
        """
        Mark the current segment as finished.

        Returns:
            The completed segment metadata.
        """

        with self._lock:
            if self._current_segment is None:
                raise SegmentError(
                    "No active recording segment to finish."
                )

            segment = self._current_segment
            segment.end_time = time()

            self.logger.info(
                "Recording segment finished: %s (%.2f seconds)",
                segment.file_path,
                segment.duration,
            )

            self._current_segment = None
            self._segment_started_monotonic = None

            return segment

    def reset(self) -> None:
        """
        Clear the active segment state.

        Intended for controlled shutdown or recovery.
        This does not delete or modify the video file.
        """

        with self._lock:
            self._current_segment = None
            self._segment_started_monotonic = None

            self.logger.info("Segment manager state reset.")
