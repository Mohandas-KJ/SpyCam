"""Optional Linux webcam hardware validation tests (opt-in via SPYCAM_HARDWARE_TEST=1)."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep, time
import unittest
from unittest.mock import MagicMock

import cv2

from spycam.config.settings import (
    CameraSettings,
    DetectionSettings,
    RecordingSettings,
    Settings,
    StorageSettings,
    StreamingSettings,
)
from spycam.detection.detector import Detection
from spycam.runtime import SpyCamRuntime


RUN_HARDWARE = os.environ.get("SPYCAM_HARDWARE_TEST") == "1"


@unittest.skipUnless(
    RUN_HARDWARE,
    "Set SPYCAM_HARDWARE_TEST=1 to run tests requiring a physical Linux webcam.",
)
class TestHardwareWebcam(unittest.TestCase):
    """Validate real /dev/video0 capture, MP4 recording, and clean shutdown."""

    def test_real_webcam_capture_recording_and_release(self) -> None:
        with TemporaryDirectory() as tmp:
            settings = Settings(
                camera=CameraSettings(device=0, resolution="1280x720", fps=30),
                detection=DetectionSettings(enabled=True, sample_fps=5, cooldown_seconds=1.0),
                recording=RecordingSettings(enabled=True, segment_seconds=60, post_detection_seconds=5),
                storage=StorageSettings(directory=Path(tmp), minimum_free_space_gb=0.0),
                streaming=StreamingSettings(enabled=False),
            )

            # Mock YOLO inference so hardware test remains 100% offline without downloading weights
            fake_detector = MagicMock()
            fake_detector.settings = settings.detection
            fake_detector.is_loaded = True
            fake_detector.detect.return_value = [
                Detection(
                    label="person",
                    confidence=0.95,
                    bounding_box=(50, 50, 300, 400),
                    detected_at=time(),
                )
            ]

            runtime = SpyCamRuntime(settings=settings, detector=fake_detector)
            runtime.start()
            try:
                for _ in range(100):
                    if runtime.recorder.is_segment_active:
                        break
                    sleep(0.05)
                self.assertTrue(runtime.recorder.is_segment_active)
                sleep(0.8)
            finally:
                runtime.shutdown()

            self.assertFalse(runtime.camera_manager.is_open)
            segments = runtime.database.get_recording_segments()
            self.assertEqual(len(segments), 1)
            self.assertEqual(segments[0]["status"], "completed")
            self.assertGreater(segments[0]["file_size_bytes"], 0)

            cap = cv2.VideoCapture(segments[0]["file_path"])
            self.assertTrue(cap.isOpened())
            ok, frame = cap.read()
            cap.release()
            self.assertTrue(ok)
            self.assertEqual(frame.shape[:2], (720, 1280))
            self.assertGreater(float(frame.mean()), 5.0)


if __name__ == "__main__":
    unittest.main()
