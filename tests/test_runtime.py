"""End-to-end integration tests for SpyCamRuntime."""

import logging
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from time import sleep, time
import unittest
from unittest.mock import MagicMock

import cv2
import httpx
import numpy as np

from spycam.config.settings import (
    CameraSettings,
    DetectionSettings,
    RecordingSettings,
    Settings,
    StorageSettings,
    StreamingSettings,
)
from spycam.detection.detector import Detection
from spycam.runtime import RUNTIME_STATE_FILENAME, SpyCamRuntime, SpyCamRuntimeError
from spycam.utils.logger import LOGGER_NAME


VALID_TOKEN = "R" * 40


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def clear_spycam_logger_handlers() -> None:
    logger = logging.getLogger(LOGGER_NAME)
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


class FakeCameraManager:
    """In-memory CameraManager stand-in producing synthetic BGR frames."""

    def __init__(self, width: int = 160, height: int = 120, fps: float = 15.0) -> None:
        self._open = False
        self._width = width
        self._height = height
        self._fps = fps
        self.read_calls = 0
        self.closed_count = 0

    @property
    def is_open(self) -> bool:
        return self._open

    @property
    def actual_resolution(self) -> tuple[int, int]:
        return self._width, self._height

    @property
    def actual_fps(self) -> float:
        return self._fps

    def open(self) -> None:
        self._open = True

    def read(self):
        if not self._open:
            return False, None
        self.read_calls += 1
        sleep(0.02)
        frame = np.full(
            (self._height, self._width, 3),
            (self.read_calls * 10) % 255,
            dtype=np.uint8,
        )
        return True, frame

    def close(self) -> None:
        if self._open:
            self._open = False
            self.closed_count += 1


class TestSpyCamRuntime(unittest.TestCase):
    """Verify full lifecycle: detection triggers recording, streaming auth, and shutdown."""

    def tearDown(self) -> None:
        clear_spycam_logger_handlers()

    def test_end_to_end_triggered_recording_streaming_and_clean_shutdown(self) -> None:
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            port = find_free_port()
            settings = Settings(
                camera=CameraSettings(device=0, resolution="160x120", fps=15),
                detection=DetectionSettings(
                    enabled=True,
                    confidence=0.65,
                    sample_fps=10,
                    cooldown_seconds=0.1,
                ),
                recording=RecordingSettings(
                    enabled=True,
                    segment_seconds=60,
                    post_detection_seconds=180,
                ),
                storage=StorageSettings(
                    directory=base,
                    retention_days=30,
                    minimum_free_space_gb=0.0,
                ),
                streaming=StreamingSettings(
                    enabled=True,
                    host="127.0.0.1",
                    port=port,
                ),
            )

            camera = FakeCameraManager()
            fake_detector = MagicMock()
            fake_detector.settings = settings.detection
            fake_detector.is_loaded = True
            fake_detector.detect.side_effect = [
                [],  # First frame idle
                [
                    Detection(
                        label="person",
                        confidence=0.93,
                        bounding_box=(12, 18, 90, 110),
                        detected_at=time(),
                    )
                ],
            ] + [[] for _ in range(100)]

            runtime = SpyCamRuntime(
                settings=settings,
                camera_manager=camera,
                detector=fake_detector,
                token=VALID_TOKEN,
            )
            runtime.start()

            try:
                self.assertTrue(runtime.is_running)
                self.assertTrue((base / RUNTIME_STATE_FILENAME).exists())

                for _ in range(100):
                    if runtime.recorder is not None and runtime.recorder.is_segment_active:
                        break
                    sleep(0.02)

                self.assertTrue(runtime.event_manager.is_detection_active)
                self.assertTrue(runtime.recorder.is_segment_active)
                sleep(0.15)

                health_resp = httpx.get(f"http://127.0.0.1:{port}/health", timeout=2.0)
                self.assertEqual(health_resp.status_code, 200)
                self.assertTrue(health_resp.json()["recording_active"])

                unauth = httpx.get(f"http://127.0.0.1:{port}/stream", timeout=2.0)
                self.assertEqual(unauth.status_code, 401)
            finally:
                runtime.shutdown()

            runtime.shutdown()

            self.assertFalse(runtime.is_running)
            self.assertFalse(camera.is_open)
            self.assertFalse((base / RUNTIME_STATE_FILENAME).exists())

            segments = runtime.database.get_recording_segments()
            self.assertEqual(len(segments), 1)
            self.assertEqual(segments[0]["status"], "completed")
            self.assertGreater(segments[0]["file_size_bytes"], 0)

            cap = cv2.VideoCapture(segments[0]["file_path"])
            self.assertTrue(cap.isOpened())
            ok, _ = cap.read()
            cap.release()
            self.assertTrue(ok)

            events = runtime.database.get_detection_events()
            self.assertGreaterEqual(len(events), 1)
            self.assertEqual(events[0]["bbox_x1"], 12)
            self.assertEqual(events[0]["bbox_y2"], 110)

    def test_runtime_stops_recording_when_detection_window_expires(self) -> None:
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            settings = Settings(
                camera=CameraSettings(device=0, resolution="160x120", fps=15),
                detection=DetectionSettings(enabled=True, sample_fps=20, cooldown_seconds=0.1),
                recording=RecordingSettings(
                    enabled=True,
                    segment_seconds=60,
                    post_detection_seconds=1,
                ),
                storage=StorageSettings(directory=base, minimum_free_space_gb=0.0),
                streaming=StreamingSettings(enabled=False),
            )

            camera = FakeCameraManager()
            fake_detector = MagicMock()
            fake_detector.settings = settings.detection
            fake_detector.is_loaded = True
            fake_detector.detect.side_effect = [
                [
                    Detection(
                        label="person",
                        confidence=0.90,
                        bounding_box=(5, 5, 40, 80),
                        detected_at=time(),
                    )
                ]
            ] + [[] for _ in range(200)]

            runtime = SpyCamRuntime(
                settings=settings,
                camera_manager=camera,
                detector=fake_detector,
            )
            runtime.start()
            try:
                for _ in range(100):
                    if runtime.recorder.is_segment_active:
                        break
                    sleep(0.02)
                self.assertTrue(runtime.recorder.is_segment_active)

                # Wait past post_detection_seconds=1 -> recorder returns to idle
                for _ in range(120):
                    if not runtime.recorder.is_segment_active:
                        break
                    sleep(0.02)

                self.assertFalse(runtime.event_manager.is_detection_active)
                self.assertFalse(runtime.recorder.is_segment_active)
                self.assertTrue(runtime.is_running)

                segments = runtime.database.get_recording_segments()
                self.assertEqual(len(segments), 1)
                self.assertEqual(segments[0]["status"], "completed")
            finally:
                runtime.shutdown()

    def test_runtime_with_recording_and_streaming_disabled(self) -> None:
        with TemporaryDirectory() as tmp:
            settings = Settings(
                camera=CameraSettings(device=0, resolution="160x120", fps=15),
                detection=DetectionSettings(enabled=False),
                recording=RecordingSettings(enabled=False),
                storage=StorageSettings(directory=Path(tmp), minimum_free_space_gb=0.0),
                streaming=StreamingSettings(enabled=False),
            )
            camera = FakeCameraManager()
            runtime = SpyCamRuntime(settings=settings, camera_manager=camera)
            runtime.start()
            try:
                self.assertTrue(runtime.is_running)
                status = runtime.get_status()
                self.assertTrue(status["camera_open"])
                self.assertFalse(status["recording_enabled"])
                self.assertFalse(status["detection_enabled"])
                self.assertFalse(status["streaming_enabled"])
            finally:
                runtime.shutdown()
            self.assertFalse(camera.is_open)

    def test_startup_failure_rolls_back_resources(self) -> None:
        with TemporaryDirectory() as tmp:
            settings = Settings(
                storage=StorageSettings(directory=Path(tmp), minimum_free_space_gb=0.0),
                streaming=StreamingSettings(enabled=False),
            )
            broken_camera = MagicMock()
            broken_camera.is_open = False
            broken_camera.open.side_effect = RuntimeError("no webcam found")

            runtime = SpyCamRuntime(settings=settings, camera_manager=broken_camera)
            with self.assertRaises(SpyCamRuntimeError):
                runtime.start()
            self.assertFalse(runtime.is_running)
            self.assertFalse((Path(tmp) / RUNTIME_STATE_FILENAME).exists())


if __name__ == "__main__":
    unittest.main()
