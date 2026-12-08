"""
SpyCam - Video Recorder

Records frames supplied by FrameHub into segmented MP4 files.
When configured with a trigger predicate (e.g. DetectionEventManager),
recording activates only while a person-detection window is active,
rotates segments automatically, and persists segment metadata in SQLite.
"""

from collections.abc import Callable
import logging
from threading import Event, Lock, Thread
from time import monotonic

import cv2
import numpy as np

from spycam.camera.frames import FrameHub, FrameQueueOverflowError, FrameSubscription
from spycam.recording.segments import RecordingSegment, SegmentManager
from spycam.storage.database import DatabaseManager
from spycam.storage.manager import StorageManager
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
        fps: float = 30.0,
        should_record: Callable[[], bool] | None = None,
        queue_maxsize: int = 150,
        disk_check_interval_seconds: float = 30.0,
        logger: logging.Logger | None = None,
    ) -> None:
        if fps <= 0:
            raise ValueError("Recording FPS must be positive.")
        if queue_maxsize < 1:
            raise ValueError("queue_maxsize must be at least 1.")

        self.frame_hub = frame_hub
        self.segment_manager = segment_manager
        self.storage_manager = storage_manager
        self.database = database
        self.fps = float(fps)
        self._should_record = should_record or (lambda: True)
        self.queue_maxsize = queue_maxsize
        self.disk_check_interval_seconds = disk_check_interval_seconds

        self.logger = logger or get_logger("recorder")

        self._stop_event = Event()
        self._thread: Thread | None = None
        self._lock = Lock()
        self._subscription: FrameSubscription | None = None

        self._writer: cv2.VideoWriter | None = None
        self._active_segment: RecordingSegment | None = None
        self._active_segment_id: int | None = None
        self._segment_dimensions: tuple[int, int] | None = None
        self._segment_frames_written = 0
        self._last_disk_check_monotonic = 0.0

        self._last_error: str | None = None

    @property
    def is_recording(self) -> bool:
        """Check whether the recording worker thread is running."""
        with self._lock:
            return (
                self._thread is not None
                and self._thread.is_alive()
                and not self._stop_event.is_set()
            )

    @property
    def is_segment_active(self) -> bool:
        """Return True while an MP4 segment file is actively open for writing."""
        with self._lock:
            return self._writer is not None and self._active_segment_id is not None

    @property
    def active_segment_id(self) -> int | None:
        """Return the database ID of the currently open recording segment, if any."""
        with self._lock:
            return self._active_segment_id

    @property
    def last_error(self) -> str | None:
        """Return the most recent recording error, if any."""
        with self._lock:
            return self._last_error

    def start(self) -> None:
        """Start the recording worker in a background thread."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise RecorderError("Recorder is already running.")

            self._stop_event.clear()
            self._last_error = None
            self._subscription = self.frame_hub.subscribe(
                consumer_name="recorder",
                maxsize=self.queue_maxsize,
                drop_oldest=False,
            )

            self._thread = Thread(
                target=self._recording_loop,
                name="SpyCamRecorder",
                daemon=True,
            )
            self._thread.start()

        self.logger.info("Recording worker started.")

    def stop(self, timeout: float | None = 10.0) -> None:
        """Request recording shutdown and wait for the worker to finalize."""
        with self._lock:
            thread = self._thread
            subscription = self._subscription

        if thread is None:
            if subscription is not None:
                subscription.unsubscribe()
            return

        self._stop_event.set()
        thread.join(timeout=timeout)

        if thread.is_alive():
            raise RecorderError(
                "Recorder did not stop within the specified timeout."
            )

        with self._lock:
            self._thread = None
            error = self._last_error

        self.logger.info("Recording stopped.")

        if error:
            raise RecorderError(f"Recording stopped after an error: {error}")

    def _open_segment(self, frame: np.ndarray) -> None:
        """Create a new MP4 video file and register its metadata in SQLite."""
        self.storage_manager.ensure_minimum_free_space()
        self._last_disk_check_monotonic = monotonic()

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
            segment.file_path.unlink(missing_ok=True)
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
            segment.file_path.unlink(missing_ok=True)
            raise

        with self._lock:
            self._writer = writer
            self._active_segment = segment
            self._active_segment_id = segment_id
            self._segment_dimensions = (width, height)
            self._segment_frames_written = 0

        self.logger.info("Recording segment opened: %s", segment.file_path)

    def _close_segment(self, failed: bool = False) -> None:
        """Release the video writer and update segment metadata."""
        with self._lock:
            if self._writer is None:
                return

            writer = self._writer
            segment = self._active_segment
            segment_id = self._active_segment_id
            frames_written = self._segment_frames_written

            self._writer = None
            self._active_segment = None
            self._active_segment_id = None
            self._segment_dimensions = None
            self._segment_frames_written = 0

        writer.release()

        if segment is None or segment_id is None:
            return

        completed_segment = self.segment_manager.finish_segment()

        try:
            file_size = (
                completed_segment.file_path.stat().st_size
                if completed_segment.file_path.exists()
                else 0
            )

            if failed or frames_written == 0 or file_size <= 0:
                self.database.mark_recording_failed(segment_id)
                self.logger.warning(
                    "Recording segment marked failed: %s (frames=%d, bytes=%d)",
                    completed_segment.file_path,
                    frames_written,
                    file_size,
                )
                return

            self.database.complete_recording_segment(
                segment_id=segment_id,
                file_size_bytes=file_size,
                end_time=completed_segment.end_time,
            )

            self.logger.info(
                "Recording segment saved: %s (%d frames, %d bytes)",
                completed_segment.file_path,
                frames_written,
                file_size,
            )

        except Exception:
            self.logger.exception(
                "Unable to update database for segment %s",
                segment_id,
            )
            raise

    def _recording_loop(self) -> None:
        """Consume ordered frames from FrameHub and record when triggered."""
        subscription = self._subscription

        try:
            self.storage_manager.initialize()
            self.storage_manager.ensure_minimum_free_space()

            while not self._stop_event.is_set():
                if subscription is None:
                    break

                try:
                    result = subscription.get(timeout=0.25)
                except FrameQueueOverflowError:
                    raise

                if result is None:
                    if not self._should_record() and self._writer is not None:
                        self._close_segment()
                    if self.frame_hub.is_closed or subscription.is_closed:
                        break
                    continue

                frame_id, frame = result

                if not isinstance(frame, np.ndarray) or frame.size == 0:
                    self.logger.warning("Ignoring invalid frame %s.", frame_id)
                    continue

                if not self._should_record():
                    if self._writer is not None:
                        self._close_segment()
                    continue

                now_mono = monotonic()
                if (
                    self._writer is not None
                    and (now_mono - self._last_disk_check_monotonic)
                    >= self.disk_check_interval_seconds
                ):
                    self.storage_manager.ensure_minimum_free_space()
                    self._last_disk_check_monotonic = now_mono

                height, width = frame.shape[:2]
                dimensions_changed = (
                    self._segment_dimensions is not None
                    and self._segment_dimensions != (width, height)
                )

                if self._writer is not None and (
                    self.segment_manager.should_rotate() or dimensions_changed
                ):
                    self._close_segment()

                if self._writer is None:
                    self._open_segment(frame)

                if not self._writer.isOpened():
                    raise RecorderError("VideoWriter closed unexpectedly.")

                self._writer.write(frame)
                with self._lock:
                    self._segment_frames_written += 1

            self._close_segment()

        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)

            self.logger.exception("Recording worker encountered an error.")

            try:
                self._close_segment(failed=True)
            except Exception:
                self.logger.exception(
                    "Unable to finalize failed recording segment."
                )

        finally:
            if self._writer is not None:
                try:
                    self._close_segment(failed=True)
                except Exception:
                    self.logger.exception("Final recorder cleanup failed.")

            if subscription is not None:
                subscription.unsubscribe()
                with self._lock:
                    if self._subscription is subscription:
                        self._subscription = None

            self.logger.info("Recording worker exited.")
