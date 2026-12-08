"""Unit and integration tests for detection-triggered VideoRecorder."""

from pathlib import Path
import shutil
import signal
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
from time import sleep
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from spycam.camera.frames import FrameHub
from spycam.config.settings import StorageSettings
from spycam.recording.recorder import RecorderError, VideoRecorder
from spycam.recording.segments import SegmentManager
from spycam.storage.database import DatabaseManager
from spycam.storage.manager import StorageManager


def make_color_frame(width: int = 160, height: int = 120, color: int = 100) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :] = (color, 50, 200)
    return frame


class TestVideoRecorder(unittest.TestCase):
    """Validate detection-triggered recording, rotation, MP4 playability, and failure handling."""

    def test_idle_when_not_triggered_and_records_playable_mp4_when_triggered(self) -> None:
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            storage = StorageManager(
                StorageSettings(directory=base, minimum_free_space_gb=0.0)
            )
            storage.initialize()
            db = DatabaseManager(base / "spycam.db")
            segments = SegmentManager(storage.recordings_directory, segment_seconds=60)
            hub = FrameHub()

            trigger = Event()
            recorder = VideoRecorder(
                frame_hub=hub,
                segment_manager=segments,
                storage_manager=storage,
                database=db,
                fps=15.0,
                should_record=trigger.is_set,
            )

            recorder.start()
            # Publish frames while idle -> no segment created
            for i in range(5):
                hub.publish(make_color_frame(color=i * 10))
                sleep(0.01)

            self.assertFalse(recorder.is_segment_active)
            self.assertIsNone(recorder.active_segment_id)
            self.assertEqual(db.get_recording_segments(), [])

            # Trigger recording -> active segment opens and writes playable frames
            trigger.set()
            for i in range(12):
                hub.publish(make_color_frame(color=(i * 15) % 255))
                sleep(0.015)

            for _ in range(50):
                if recorder.is_segment_active:
                    break
                sleep(0.01)
            self.assertTrue(recorder.is_segment_active)
            self.assertIsNotNone(recorder.active_segment_id)

            # Clear trigger -> segment finalizes cleanly
            trigger.clear()
            for _ in range(60):
                if not recorder.is_segment_active:
                    break
                sleep(0.01)

            recorder.stop()
            hub.close()

            rows = db.get_recording_segments()
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["status"], "completed")
            self.assertEqual(row["width"], 160)
            self.assertEqual(row["height"], 120)
            self.assertGreater(row["file_size_bytes"], 0)

            mp4_path = Path(row["file_path"])
            self.assertTrue(mp4_path.exists())
            cap = cv2.VideoCapture(str(mp4_path))
            self.assertTrue(cap.isOpened())
            ok, read_frame = cap.read()
            cap.release()
            self.assertTrue(ok)
            self.assertEqual(read_frame.shape, (120, 160, 3))

    def test_segment_rotation_creates_multiple_completed_segments(self) -> None:
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            storage = StorageManager(
                StorageSettings(directory=base, minimum_free_space_gb=0.0)
            )
            storage.initialize()
            db = DatabaseManager(base / "spycam.db")
            segments = SegmentManager(storage.recordings_directory, segment_seconds=1)
            hub = FrameHub()

            recorder = VideoRecorder(
                frame_hub=hub,
                segment_manager=segments,
                storage_manager=storage,
                database=db,
                fps=10.0,
            )
            recorder.start()

            for _ in range(15):
                hub.publish(make_color_frame())
                sleep(0.1)

            recorder.stop()
            hub.close()

            rows = db.get_recording_segments()
            self.assertGreaterEqual(len(rows), 2)
            for row in rows:
                self.assertEqual(row["status"], "completed")
                self.assertGreater(row["file_size_bytes"], 0)

    def test_queue_overflow_marks_active_segment_failed(self) -> None:
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            storage = StorageManager(
                StorageSettings(directory=base, minimum_free_space_gb=0.0)
            )
            storage.initialize()
            db = DatabaseManager(base / "spycam.db")
            segments = SegmentManager(storage.recordings_directory, segment_seconds=60)
            hub = FrameHub()

            slow_writer = MagicMock()
            slow_writer.isOpened.return_value = True

            def slow_write(_frame) -> None:
                sleep(0.15)

            slow_writer.write.side_effect = slow_write

            with patch("spycam.recording.recorder.cv2.VideoWriter", return_value=slow_writer):
                recorder = VideoRecorder(
                    frame_hub=hub,
                    segment_manager=segments,
                    storage_manager=storage,
                    database=db,
                    fps=10.0,
                    prefer_ffmpeg=False,
                    queue_maxsize=2,
                )
                recorder.start()

                # First frame opens the segment and enters slow_write
                hub.publish(make_color_frame())
                for _ in range(50):
                    if recorder.is_segment_active:
                        break
                    sleep(0.01)

                # Publish 4 more frames while slow_write blocks -> overflows maxsize=2
                for _ in range(4):
                    hub.publish(make_color_frame())

                for _ in range(100):
                    if recorder.last_error is not None:
                        break
                    sleep(0.01)

                with self.assertRaises(RecorderError):
                    recorder.stop()
            hub.close()

            rows = db.get_recording_segments()
            self.assertGreaterEqual(len(rows), 1)
            self.assertTrue(any(r["status"] == "failed" for r in rows))

    def test_force_landscape_rotates_portrait_frame_before_saving(self) -> None:
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            storage = StorageManager(
                StorageSettings(directory=base, minimum_free_space_gb=0.0)
            )
            storage.initialize()
            db = DatabaseManager(base / "spycam.db")
            segments = SegmentManager(storage.recordings_directory, segment_seconds=60)
            hub = FrameHub()

            recorder = VideoRecorder(
                frame_hub=hub,
                segment_manager=segments,
                storage_manager=storage,
                database=db,
                fps=10.0,
                force_landscape=True,
            )
            recorder.start()
            for _ in range(5):
                # Portrait 120x160 (width=120, height=160)
                hub.publish(make_color_frame(width=120, height=160))
                sleep(0.02)
            recorder.stop()
            hub.close()

            rows = db.get_recording_segments()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["status"], "completed")
            self.assertEqual(rows[0]["width"], 160)
            self.assertEqual(rows[0]["height"], 120)

            cap = cv2.VideoCapture(rows[0]["file_path"])
            ok, f = cap.read()
            cap.release()
            self.assertTrue(ok)
            self.assertEqual(f.shape, (120, 160, 3))

    def test_ffmpeg_writer_uses_new_session_and_produces_non_black_h264_mp4(self) -> None:
        if shutil.which("ffmpeg") is None:
            self.skipTest("ffmpeg not installed")

        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            storage = StorageManager(
                StorageSettings(directory=base, minimum_free_space_gb=0.0)
            )
            storage.initialize()
            db = DatabaseManager(base / "spycam.db")
            segments = SegmentManager(storage.recordings_directory, segment_seconds=60)
            hub = FrameHub()

            recorder = VideoRecorder(
                frame_hub=hub,
                segment_manager=segments,
                storage_manager=storage,
                database=db,
                fps=10.0,
                prefer_ffmpeg=True,
            )
            recorder.start()

            for i in range(10):
                hub.publish(make_color_frame(width=160, height=120, color=80 + i * 5))
                sleep(0.02)

            for _ in range(50):
                if recorder.is_segment_active:
                    break
                sleep(0.01)

            # Verify child ffmpeg is isolated in its own session (not killed by terminal SIGINT)
            proc = getattr(recorder._writer, "_process", None)
            self.assertIsNotNone(proc)
            import os
            self.assertNotEqual(os.getsid(proc.pid), os.getsid(os.getpid()))

            recorder.stop()
            hub.close()

            rows = db.get_recording_segments()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["status"], "completed")
            self.assertGreater(rows[0]["file_size_bytes"], 0)

            cap = cv2.VideoCapture(rows[0]["file_path"])
            ok, read_frame = cap.read()
            cap.release()
            self.assertTrue(ok)
            self.assertGreater(float(read_frame.mean()), 20.0)

            codec = subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=codec_name",
                    "-of",
                    "csv=p=0",
                    rows[0]["file_path"],
                ],
                text=True,
            ).strip()
            self.assertIn(codec, ("vp9", "h264"))

            if shutil.which("cvlc") is not None:
                vlc_res = subprocess.run(
                    [
                        "cvlc",
                        "-vv",
                        "--intf",
                        "dummy",
                        "--vout",
                        "dummy",
                        "--aout",
                        "dummy",
                        "--play-and-exit",
                        rows[0]["file_path"],
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertIn("Received first picture", vlc_res.stderr + vlc_res.stdout)


if __name__ == "__main__":
    unittest.main()
