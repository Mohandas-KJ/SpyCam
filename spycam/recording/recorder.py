
"""
SpyCam - Video Recorder

Continuously records frames supplied by FrameHub.
Automatically rotates video segments and stores their metadata
in the SQLite database.
"""

import logging
from threading import Event, Lock, Thread
from pathlib import Path

import cv2
import numpy as np

from spycam.camera.frames import FrameHub
from spycam.storage.database import DatabaseManager
from spycam.storage.manager import StorageManager
from spycam.recording.segments import SegmentManager, RecordingSegment
from spycam.utils.logger import get_logger


class RecorderError(Exception):
    """Raised when a recording operation fails."""


class VideoRecorder:
    """Records shared camera frames into segmented MP4 files."""

    def __init__(
        self,
        frame_hub: FrameHub,
        segment_manager: SegmentManager,
        storage_manager: StorageManager,
        database: DatabaseManager,
        fps: int = 30,
        logger: logging.Logger | None = None,
    ) -> None:
        if fps < 1:
            raise ValueError("Recording FPS must be positive.")

        self.frame_hub = frame_hub
        self.segment_manager = segment_manager
        self.storage_manager = storage_manager
        self.database = database
        self.fps = fps

        self.logger = logger or get_logger("recorder")

        self._stop_event = Event()
        self._thread: Thread | None = None
        self._lock = Lock()

        self._writer: cv2.VideoWriter | None = None
        self._active_segment: RecordingSegment | None = None
        self._active_segment_id: int | None = None

        self._last_error: str | None = None

    @property
    def is_recording(self) -> bool:
        """Check whether the recording worker is running."""

        return (
            self._thread is not None
            and self._thread.is_alive()
            and not self._stop_event.is_set()
        )

    @property
    def last_error(self) -> str | None:
        """Return the most recent recording error, if any."""

        return self._last_error

    def start(self) -> None:
        """Start continuous recording in a background thread."""

        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise RecorderError("Recorder is already running.")

            self._stop_event.clear()
            self._last_error = None

            self._thread = Thread(
                target=self._recording_loop,
                name="SpyCamRecorder",
                daemon=True,
            )

            self._thread.start()

            self.logger.info("Continuous recording started.")

    def stop(self, timeout: float | None = 10.0) -> None:
        """Request recording shutdown and wait for the worker."""

        thread = self._thread

        if thread is None:
            return

        self._stop_event.set()
        thread.join(timeout=timeout)

        if thread.is_alive():
            raise RecorderError(
                "Recorder did not stop within the specified timeout."
            )

        self.logger.info("Recording stopped.")

        if self._last_error:
            raise RecorderError(
                f"Recording stopped after an error: {self._last_error}"
            )

    def _open_segment(self, frame: np.ndarray) -> None:
        """Create a new video file and register its metadata."""

        self.storage_manager.ensure_minimum_free_space()

        height, width = frame.shape[:2]

        segment = self.segment_manager.start_segment()

        writer = cv2.VideoWriter(
            str(segment.file_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.fps,
            (width, height),
        )

        if not writer.isOpened():
            writer.release()
            self.segment_manager.finish_segment()

            raise RecorderError(
                f"Unable to create video file: {segment.file_path}"
            )

        try:
            segment_id = self.database.create_recording_segment(
                segment.file_path,
                segment.start_time,
            )

        except Exception:
            writer.release()
            self.segment_manager.finish_segment()
            raise

        self._writer = writer
        self._active_segment = segment
        self._active_segment_id = segment_id

        self.logger.info(
            "Recording segment opened: %s",
            segment.file_path,
        )

    def _close_segment(self, failed: bool = False) -> None:
        """Release the video writer and update segment metadata."""

        if self._writer is None:
            return

        writer = self._writer
        segment = self._active_segment
        segment_id = self._active_segment_id

        self._writer = None
        self._active_segment = None
        self._active_segment_id = None

        writer.release()

        if segment is None or segment_id is None:
            return

        completed_segment = self.segment_manager.finish_segment()

        try:
            if failed:
                self.database.mark_recording_failed(segment_id)
                return

            file_size = (
                completed_segment.file_path.stat().st_size
                if completed_segment.file_path.exists()
                else 0
            )

            self.database.complete_recording_segment(
                segment_id=segment_id,
                file_size_bytes=file_size,
                end_time=completed_segment.end_time,
            )

            self.logger.info(
                "Recording segment saved: %s (%s bytes)",
                completed_segment.file_path,
                file_size,
            )

        except Exception:
            self.logger.exception(
                "Unable to update database for segment %s",
                segment_id,
            )
            raise

    def _recording_loop(self) -> None:
        """Continuously consume frames and write video segments."""

        last_frame_id = 0

        try:
            self.storage_manager.initialize()
            self.storage_manager.ensure_minimum_free_space()

            while not self._stop_event.is_set():
                result = self.frame_hub.wait_for_new_frame(
                    last_frame_id=last_frame_id,
                    timeout=1.0,
                )

                if result is None:
                    continue

                frame_id, frame = result
                last_frame_id = frame_id

                if not isinstance(frame, np.ndarray) or frame.size == 0:
                    self.logger.warning(
                        "Ignoring invalid frame %s.",
                        frame_id,
                    )
                    continue

                if (
                    self._active_segment is not None
                    and self.segment_manager.should_rotate()
                ):
                    self._close_segment()

                if self._writer is None:
                    self._open_segment(frame)

                self._writer.write(frame)

            self._close_segment()

        except Exception as exc:
            self._last_error = str(exc)

            self.logger.exception(
                "Recording worker encountered an error."
            )

            try:
                self._close_segment(failed=True)

            except Exception:
                self.logger.exception(
                    "Unable to finalize failed recording segment."
                )

        finally:
            # Ensure no video writer remains open.
            if self._writer is not None:
                try:
                    self._close_segment(failed=True)
                except Exception:
                    self.logger.exception(
                        "Final recorder cleanup failed."
                    )

            self.logger.info("Recording worker exited.")
