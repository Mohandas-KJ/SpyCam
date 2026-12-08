"""Unit tests for the SpyCam CLI commands."""

from pathlib import Path
import os
import socket
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from typer.testing import CliRunner

from spycam.camera.frames import FrameHub
from spycam.cli.commands import app
from spycam.config.settings import StreamingSettings
from spycam.storage.database import DatabaseManager
from spycam.streaming.credentials import CREDENTIALS_ENV_VAR, WebCredentialStore
from spycam.streaming.security import StreamingSecurity
from spycam.streaming.server import StreamingServer


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class TestCLI(unittest.TestCase):
    """Validate CLI commands, DB reporting, camera checks, and error handling."""

    def setUp(self) -> None:
        self.runner = CliRunner()

    def test_version_command(self) -> None:
        result = self.runner.invoke(app, ["version"])
        self.assertEqual(result.exit_code, 0)
        self.assertIn("SpyCam v0.1.0", result.stdout)

    def test_missing_config_exits_nonzero(self) -> None:
        result = self.runner.invoke(app, ["status", "--config", "/nonexistent/cfg.yaml"])
        self.assertEqual(result.exit_code, 1)

    def test_status_events_and_recordings_with_empty_and_populated_db(self) -> None:
        with TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "config.yaml"
            storage_dir = Path(tmp) / "data"
            cfg.write_text(
                f"storage:\n  directory: {storage_dir}\nstreaming:\n  enabled: false\n",
                encoding="utf-8",
            )

            # Before any DB exists
            status_res = self.runner.invoke(app, ["status", "--config", str(cfg)])
            self.assertEqual(status_res.exit_code, 0)
            self.assertIn("SpyCam process: Stopped", status_res.stdout)
            self.assertIn("Not initialized yet", status_res.stdout)
            self.assertFalse((storage_dir / "spycam.db").exists())

            # Populate DB and re-check
            db = DatabaseManager(storage_dir / "spycam.db")
            seg_id = db.create_recording_segment("/tmp/seg.mp4", start_time=1000.0)
            db.complete_recording_segment(seg_id, file_size_bytes=1024, end_time=1010.0)
            db.add_detection_event(
                confidence=0.91,
                detected_at=1002.0,
                segment_id=seg_id,
                bounding_box=(5, 6, 50, 60),
            )

            events_res = self.runner.invoke(app, ["events", "--config", str(cfg)])
            self.assertEqual(events_res.exit_code, 0)
            self.assertIn("conf=0.91", events_res.stdout)
            self.assertIn("(5,6,50,60)", events_res.stdout)

            rec_res = self.runner.invoke(app, ["recordings", "--config", str(cfg)])
            self.assertEqual(rec_res.exit_code, 0)
            self.assertIn("completed", rec_res.stdout)
            self.assertIn("/tmp/seg.mp4", rec_res.stdout)

    def test_camera_command_with_mock_camera(self) -> None:
        with TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "config.yaml"
            cfg.write_text(f"storage:\n  directory: {tmp}\n", encoding="utf-8")

            mock_cam = MagicMock()
            mock_cam.__enter__.return_value = mock_cam
            mock_cam.actual_resolution = (1280, 720)
            mock_cam.actual_fps = 30.0
            mock_cam.read.return_value = (True, np.zeros((720, 1280, 3), dtype=np.uint8))

            with patch("spycam.cli.commands.CameraManager", return_value=mock_cam):
                result = self.runner.invoke(app, ["camera", "--config", str(cfg)])

            self.assertEqual(result.exit_code, 0)
            self.assertIn("Camera opened: 1280x720 @ 30.00 FPS", result.stdout)
            self.assertIn("Test frame captured", result.stdout)

    def test_status_queries_running_health_endpoint(self) -> None:
        with TemporaryDirectory() as tmp:
            port = find_free_port()
            cfg = Path(tmp) / "config.yaml"
            cfg.write_text(
                f"storage:\n  directory: {tmp}\n"
                f"streaming:\n  enabled: true\n  host: 127.0.0.1\n  port: {port}\n",
                encoding="utf-8",
            )
            hub = FrameHub()
            server = StreamingServer(
                settings=StreamingSettings(host="127.0.0.1", port=port),
                frame_hub=hub,
                security=StreamingSecurity(token="T" * 32),
                status_provider=lambda: {
                    "camera_open": True,
                    "frames_captured": 42,
                    "recording_active": True,
                    "active_segment_id": 3,
                    "detection_window_active": True,
                    "detection_seconds_remaining": 175.0,
                },
            )
            server.start()
            try:
                result = self.runner.invoke(app, ["status", "--config", str(cfg)])
            finally:
                server.stop()
                hub.close()

            self.assertEqual(result.exit_code, 0)
            self.assertIn("SpyCam process: Running", result.stdout)
            self.assertIn("Frames captured: 42", result.stdout)
            self.assertIn("segment_id=3", result.stdout)

    def test_web_config_requires_sudo_and_saves_matching_password(self) -> None:
        with patch("spycam.cli.commands.os.geteuid", return_value=1000):
            non_root = self.runner.invoke(app, ["web", "config"])
            self.assertEqual(non_root.exit_code, 1)
            self.assertIn("sudo", non_root.output)

        with TemporaryDirectory() as tmp:
            cred_file = Path(tmp) / "web_credentials.json"
            clean_env = {k: v for k, v in os.environ.items() if k != "SUDO_GID"}
            clean_env[CREDENTIALS_ENV_VAR] = str(cred_file)
            with patch.dict(os.environ, clean_env, clear=True), \
                 patch("spycam.cli.commands.os.geteuid", return_value=0), \
                 patch(
                     "spycam.cli.commands.getpass.getpass",
                     side_effect=[
                         "FirstPass123!",
                         "MismatchPass!",
                         "ValidAdminPass123!",
                         "ValidAdminPass123!",
                     ],
                 ):
                result = self.runner.invoke(app, ["web", "config"])

            self.assertEqual(result.exit_code, 0)
            self.assertIn("Detected platform:", result.stdout)
            self.assertIn("Detected valet service:", result.stdout)
            self.assertIn("web password updated successfully", result.stdout)

            store = WebCredentialStore(cred_file)
            self.assertTrue(store.verify_password("ValidAdminPass123!"))
            self.assertFalse(store.verify_password("FirstPass123!"))


if __name__ == "__main__":
    unittest.main()
