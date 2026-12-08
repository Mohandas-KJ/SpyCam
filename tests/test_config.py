"""Unit tests for SpyCam configuration loading and validation."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pydantic import ValidationError

from spycam.config.settings import Settings, load_settings


class TestConfigSettings(unittest.TestCase):
    """Validate simplified config schema and validation rules."""

    def test_defaults_are_valid(self) -> None:
        settings = Settings()
        self.assertEqual(settings.camera.resolution, "1280x720")
        self.assertEqual(settings.camera.fps, 30)
        self.assertEqual(settings.camera.rotate, 0)
        self.assertEqual(settings.detection.cooldown_seconds, 5.0)
        self.assertEqual(settings.recording.segment_seconds, 900)
        self.assertEqual(settings.recording.post_detection_seconds, 180)
        self.assertEqual(settings.streaming.host, "0.0.0.0")
        self.assertEqual(settings.streaming.port, 8080)

    def test_loads_project_config_yaml(self) -> None:
        repo_config = Path(__file__).resolve().parents[1] / "config.yaml"
        settings = load_settings(repo_config)
        self.assertTrue(settings.recording.enabled)
        self.assertTrue(settings.detection.enabled)
        self.assertEqual(settings.camera.rotate, 90)
        self.assertEqual(settings.streaming.host, "0.0.0.0")
        self.assertEqual(settings.recording.post_detection_seconds, 180)

    def test_missing_explicit_config_raises_file_not_found(self) -> None:
        with TemporaryDirectory() as tmp:
            missing = Path(tmp) / "does_not_exist.yaml"
            with self.assertRaises(FileNotFoundError):
                load_settings(missing)

    def test_rejects_recording_enabled_when_detection_disabled(self) -> None:
        with self.assertRaises(ValidationError):
            Settings(
                detection={"enabled": False},
                recording={"enabled": True},
            )

    def test_rejects_removed_extra_fields(self) -> None:
        with self.assertRaises(ValidationError):
            Settings(recording={"continuous": True})
        with self.assertRaises(ValidationError):
            Settings(streaming={"authentication": False})
        with self.assertRaises(ValidationError):
            Settings(streaming={"access_networks": ["lan"]})

    def test_invalid_resolution_or_fps_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            Settings(camera={"resolution": "invalid"})
        with self.assertRaises(ValidationError):
            Settings(camera={"fps": 0})
        with self.assertRaises(ValidationError):
            Settings(camera={"rotate": 45})
        with self.assertRaises(ValidationError):
            Settings(streaming={"port": 80})


if __name__ == "__main__":
    unittest.main()
