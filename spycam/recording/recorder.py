"""
SpyCam - Video Recorder

Records frames supplied by FrameHub into segmented MP4 files.
Prefers FFmpeg H.264 (libopenh264, faststart) for universal browser
and media-player compatibility, falling back to OpenCV VideoWriter
when FFmpeg is unavailable.
"""

from collections.abc import Callable
import logging
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryFile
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


class _FFmpegVideoWriter:
    """Pipes BGR24 frames to FFmpeg for universal faststart MP4 output."""

    def __init__(
        self,
        file_path: Path,
        fps: float,
        width: int,
        height: int,
        logger: logging.Logger,
        encoder: str = "libvpx-vp9",
    ) -> None:
        self.file_path = file_path
        self.logger = logger
        self.codec_name = encoder
        self._had_error = False
        self._released = False
        self._stderr_file = TemporaryFile(mode="w+b")

        if encoder == "libvpx-vp9":
            codec_args = [
                "-c:v", "libvpx-vp9",
                "-deadline", "realtime",
                "-cpu-used", "8",
                "-row-mt", "1",
                "-crf", "32",
                "-b:v", "0",
                "-g", "30",
            ]
        elif encoder == "libx264":
            codec_args = [
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "23",
                "-g", "30",
            ]
        else:
            codec_args = [
                "-c:v", "libopenh264",
                "-profile:v", "constrained_baseline",
                "-b:v", "2500k",
                "-g", "30",
            ]

        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{fps:.3f}",
            "-i",
            "-",
            "-an",
            *codec_args,
            "-pix_fmt",
            "yuv420p",
            "-vf",
            "setsar=1:1",
            "-movflags",
            "+faststart",
            str(file_path),
        ]

        try:
            # Isolate FFmpeg in its own session so terminal Ctrl+C (SIGINT)
            # lets SpyCamRuntime flush stdin and finalize the MP4 cleanly.
            self._process: subprocess.Popen[bytes] | None = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=self._stderr_file,
                start_new_session=True,
            )
        except OSError as exc:
            self.logger.warning("Failed to start FFmpeg writer: %s", exc)
            self._process = None
            self._had_error = True
            self._stderr_file.close()

    @property
    def had_error(self) -> bool:
        """Return True if FFmpeg encountered an error writing or finalizing."""
        return self._had_error

    def isOpened(self) -> bool:
        return (
            not self._released
            and self._process is not None
            and self._process.poll() is None
            and self._process.stdin is not None
        )

    def write(self, frame: np.ndarray) -> None:
        if not self.isOpened() or self._process is None or self._process.stdin is None:
            self._had_error = True
            raise RecorderError("FFmpeg writer is not open.")
        try:
            self._process.stdin.write(np.ascontiguousarray(frame).tobytes())
        except (BrokenPipeError, OSError) as exc:
            self._had_error = True
            raise RecorderError(f"FFmpeg frame write failed: {exc}") from exc

    def release(self) -> None:
        if self._released:
            return
        self._released = True

        if self._process is None:
            return

        try:
            if self._process.stdin is not None:
                try:
                    self._process.stdin.close()
                except OSError:
                    pass
            rc = self._process.wait(timeout=20)
            if rc != 0:
                self._had_error = True
                self._stderr_file.seek(0)
                stderr_text = self._stderr_file.read().decode(errors="replace").strip()
                self.logger.error(
                    "FFmpeg exited with code %s for %s: %s",
                    rc,
                    self.file_path,
                    stderr_text,
                )
        except subprocess.TimeoutExpired:
            self._had_error = True
            self._process.kill()
            self._process.wait(timeout=5)
            self.logger.error("FFmpeg timed out finalizing %s", self.file_path)
        finally:
            try:
                self._stderr_file.close()
            except OSError:
                pass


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
        force_landscape: bool = True,
        prefer_ffmpeg: bool = True,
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
        self.force_landscape = force_landscape
        self.prefer_ffmpeg = prefer_ffmpeg
        self.queue_maxsize = queue_maxsize
        self.disk_check_interval_seconds = disk_check_interval_seconds

        self.logger = logger or get_logger("recorder")

        self._stop_event = Event()
        self._thread: Thread | None = None
        self._lock = Lock()
        self._subscription: FrameSubscription | None = None

        self._writer: object | None = None
        self._active_segment: RecordingSegment | None = None
        self._active_segment_id: int | None = None
        self._segment_dimensions: tuple[int, int] | None = None
        self._segment_frames_written = 0
        self._closing = False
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
        """Return True while an MP4 segment file is open or finalizing."""
        with self._lock:
            return (
                (self._writer is not None and self._active_segment_id is not None)
                or self._closing
            )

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

    def stop(self, timeout: float | None = 25.0) -> None:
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

    @staticmethod
    def _select_ffmpeg_encoder() -> str | None:
        """Pick the best universally playable FFmpeg MP4 encoder installed."""
        try:
            out = subprocess.check_output(
                ["ffmpeg", "-hide_banner", "-encoders"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            )
        except (OSError, subprocess.SubprocessError):
            return None

        for candidate in ("libvpx-vp9", "libx264", "libopenh264"):
            if candidate in out:
                return candidate
        return None

    def _create_writer(
        self,
        file_path: Path,
        width: int,
        height: int,
    ) -> tuple[object, str]:
        """Instantiate an FFmpeg universal MP4 writer with OpenCV mp4v fallback."""
        if (
            self.prefer_ffmpeg
            and width % 2 == 0
            and height % 2 == 0
            and shutil.which("ffmpeg") is not None
        ):
            encoder = self._select_ffmpeg_encoder()
            if encoder is not None:
                ff_writer = _FFmpegVideoWriter(
                    file_path=file_path,
                    fps=self.fps,
                    width=width,
                    height=height,
                    logger=self.logger,
                    encoder=encoder,
                )
                if ff_writer.isOpened():
                    return ff_writer, encoder
                ff_writer.release()

        cv_writer = cv2.VideoWriter(
            str(file_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.fps,
            (width, height),
        )
        return cv_writer, "mp4v"

    def _open_segment(self, frame: np.ndarray) -> None:
        """Create a new MP4 video file and register its metadata in SQLite."""
        self.storage_manager.ensure_minimum_free_space()
        self._last_disk_check_monotonic = monotonic()

        height, width = frame.shape[:2]
        segment = self.segment_manager.start_segment()

        writer, codec_name = self._create_writer(segment.file_path, width, height)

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
                width=width,
                height=height,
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

        self.logger.info(
            "Recording segment opened: %s (%sx%s @ %.2f FPS, codec=%s)",
            segment.file_path,
            width,
            height,
            self.fps,
            codec_name,
        )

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
            self._closing = True

        try:
            writer.release()
            writer_failed = bool(getattr(writer, "had_error", False))

            if segment is None or segment_id is None:
                return

            completed_segment = self.segment_manager.finish_segment()

            try:
                file_size = (
                    completed_segment.file_path.stat().st_size
                    if completed_segment.file_path.exists()
                    else 0
                )

                if failed or writer_failed or frames_written == 0 or file_size <= 0:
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
        finally:
            with self._lock:
                self._closing = False

    def _normalize_frame(self, frame: np.ndarray) -> np.ndarray:
        """Ensure recorded frames respect force_landscape when enabled."""
        if self.force_landscape and frame.shape[0] > frame.shape[1]:
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        return frame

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

                frame = self._normalize_frame(frame)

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
