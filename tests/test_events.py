"""Unit tests for DetectionEventManager window refresh and cooldown throttling."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep, time
import unittest

from spycam.config.settings import RecordingSettings
from spycam.detection.detector import Detection
from spycam.detection.events import DetectionEventError, DetectionEventManager
from spycam.storage.database import DatabaseManager


class TestDetectionEventManager(unittest.TestCase):
    """Validate post-detection window tracking, DB persistence, and cooldown."""

    def test_refreshes_recording_window_and_throttles_duplicate_db_writes(self) -> None:
        with TemporaryDirectory() as tmp:
            db = DatabaseManager(Path(tmp) / "spycam.db")
            seg_id = db.create_recording_segment("/tmp/test.mp4", start_time=100.0)
            manager = DetectionEventManager(
                database=db,
                settings=RecordingSettings(post_detection_seconds=180),
                cooldown_seconds=0.2,
            )

            self.assertFalse(manager.is_detection_active)

            first = [
                Detection(
                    label="person",
                    confidence=0.91,
                    bounding_box=(10, 20, 100, 200),
                    detected_at=time(),
                )
            ]
            ids1 = manager.process_detections(first, segment_id=seg_id)
            self.assertEqual(len(ids1), 1)
            self.assertTrue(manager.is_detection_active)
            self.assertGreater(manager.seconds_remaining(), 170.0)

            # Second detection within cooldown: refreshes timer but skips DB write
            second = [
                Detection(
                    label="person",
                    confidence=0.85,
                    bounding_box=(12, 22, 102, 202),
                    detected_at=time(),
                )
            ]
            ids2 = manager.process_detections(second, segment_id=seg_id)
            self.assertEqual(ids2, [])
            self.assertEqual(len(db.get_detection_events()), 1)

            # After cooldown expires: stores next event
            sleep(0.25)
            third = [
                Detection(
                    label="person",
                    confidence=0.95,
                    bounding_box=(15, 25, 105, 205),
                    detected_at=time(),
                )
            ]
            ids3 = manager.process_detections(third, segment_id=seg_id)
            self.assertEqual(len(ids3), 1)
            events = db.get_detection_events()
            self.assertEqual(len(events), 2)
            self.assertEqual(events[0]["segment_id"], seg_id)
            self.assertEqual(events[0]["bbox_x1"], 15)

    def test_rejects_invalid_confidence(self) -> None:
        with TemporaryDirectory() as tmp:
            db = DatabaseManager(Path(tmp) / "spycam.db")
            manager = DetectionEventManager(
                database=db,
                settings=RecordingSettings(post_detection_seconds=180),
            )
            bad = [
                Detection(
                    label="person",
                    confidence=1.5,
                    bounding_box=(0, 0, 10, 10),
                    detected_at=time(),
                )
            ]
            with self.assertRaises(DetectionEventError):
                manager.process_detections(bad)


if __name__ == "__main__":
    unittest.main()
