"""Unit tests for CameraManager and CaptureWorker using mocked VideoCapture."""

from time import sleep
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from spycam.camera.frames import FrameHub
from spycam.camera.manager import CameraError, CameraManager, CaptureWorker
from spycam.config.settings import CameraSettings


class TestCameraAndCaptureWorker(unittest.TestCase):
    """Validate camera initialization, capture worker publishing, and cleanup."""

    def test_open_failure_raises_camera_error(self) -> None:
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = False

        with patch("spycam.camera.manager.cv2.VideoCapture", return_value=mock_cap):
            manager = CameraManager(CameraSettings(device=0))
            with self.assertRaises(CameraError):
                manager.open()
            mock_cap.release.assert_called_once()
            self.assertFalse(manager.is_open)

    def test_capture_worker_publishes_frames_and_releases_camera_on_stop(self) -> None:
        frame = np.full((16, 16, 3), 99, dtype=np.uint8)
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FRAME_WIDTH: 1280,
            cv2.CAP_PROP_FRAME_HEIGHT: 720,
            cv2.CAP_PROP_FPS: 30.0,
        }.get(prop, 0.0)
        mock_cap.read.return_value = (True, frame)

        hub = FrameHub()
        sub = hub.subscribe("test", maxsize=10, drop_oldest=True)

        with patch("spycam.camera.manager.cv2.VideoCapture", return_value=mock_cap):
            manager = CameraManager(CameraSettings(device=0, resolution="1280x720", fps=30))
            worker = CaptureWorker(manager, hub, retry_delay=0.01)

            worker.start()
            self.assertTrue(worker.is_running)
            item = sub.get(timeout=1.0)
            self.assertIsNotNone(item)

            worker.stop()
            self.assertGreaterEqual(worker.frames_captured, 1)
            self.assertFalse(worker.is_running)
            self.assertFalse(manager.is_open)
            mock_cap.release.assert_called_once()
        hub.close()

    def test_capture_worker_stops_after_consecutive_read_failures(self) -> None:
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.return_value = 30.0
        mock_cap.read.return_value = (False, None)

        hub = FrameHub()

        with patch("spycam.camera.manager.cv2.VideoCapture", return_value=mock_cap):
            manager = CameraManager(CameraSettings(device=0))
            worker = CaptureWorker(
                manager,
                hub,
                max_consecutive_failures=3,
                retry_delay=0.005,
            )
            worker.start()

            for _ in range(100):
                if not worker.is_running:
                    break
                sleep(0.01)

            self.assertFalse(worker.is_running)
            self.assertIsNotNone(worker.last_error)
            self.assertGreaterEqual(worker.read_failures, 3)
            self.assertFalse(manager.is_open)
            worker.stop()
        hub.close()

    def test_camera_rotate_90_rotates_frame_clockwise_and_swaps_resolution(self) -> None:
        # 20x10 portrait frame (height=20, width=10) -> 10x20 landscape after 90 deg right
        portrait = np.zeros((20, 10, 3), dtype=np.uint8)
        portrait[0, 0] = [10, 20, 30]  # top-left becomes top-right after 90 CW

        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FRAME_WIDTH: 10,
            cv2.CAP_PROP_FRAME_HEIGHT: 20,
            cv2.CAP_PROP_FPS: 30.0,
        }.get(prop, 0.0)
        mock_cap.read.return_value = (True, portrait)

        with patch("spycam.camera.manager.cv2.VideoCapture", return_value=mock_cap):
            manager = CameraManager(CameraSettings(device=0, resolution="10x20", rotate=90))
            manager.open()
            self.assertEqual(manager.actual_resolution, (20, 10))
            ok, rotated = manager.read()
            self.assertTrue(ok)
            self.assertEqual(rotated.shape, (10, 20, 3))
            self.assertEqual(tuple(rotated[0, 19]), (10, 20, 30))
            manager.close()


if __name__ == "__main__":
    unittest.main()
