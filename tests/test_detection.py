"""Unit tests for PersonDetector and DetectionWorker with mocked YOLO."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from spycam.camera.frames import FrameHub
from spycam.config.settings import DetectionSettings, RecordingSettings
from spycam.detection.detector import DetectionError, DetectionWorker, PersonDetector
from spycam.detection.events import DetectionEventManager
from spycam.storage.database import DatabaseManager


def make_fake_yolo_result(boxes_data: list[tuple[int, float, list[float]]]) -> MagicMock:
    boxes = []
    for cls_id, conf, xyxy in boxes_data:
        box = MagicMock()
        box.cls = [MagicMock(item=MagicMock(return_value=cls_id))]
        box.conf = [MagicMock(item=MagicMock(return_value=conf))]
        box.xyxy = [MagicMock(tolist=MagicMock(return_value=xyxy))]
        boxes.append(box)
    result = MagicMock()
    result.boxes = boxes
    return result


class TestPersonDetectorAndWorker(unittest.TestCase):
    """Validate YOLO detection filtering, error handling, and worker pacing."""

    def test_detector_filters_person_class_only(self) -> None:
        fake_model = MagicMock()
        fake_model.predict.return_value = [
            make_fake_yolo_result(
                [
                    (0, 0.92, [10.0, 20.0, 100.0, 200.0]),
                    (2, 0.99, [5.0, 5.0, 50.0, 50.0]),  # non-person class
                ]
            )
        ]

        with patch("spycam.detection.detector.YOLO", return_value=fake_model):
            detector = PersonDetector(DetectionSettings(confidence=0.65))
            frame = np.zeros((100, 100, 3), dtype=np.uint8)
            detections = detector.detect(frame)

        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0].label, "person")
        self.assertAlmostEqual(detections[0].confidence, 0.92)
        self.assertEqual(detections[0].bounding_box, (10, 20, 100, 200))

    def test_model_load_failure_raises_detection_error(self) -> None:
        with patch("spycam.detection.detector.YOLO", side_effect=RuntimeError("missing weights")):
            detector = PersonDetector(DetectionSettings(model="missing.pt"))
            with self.assertRaises(DetectionError):
                detector.load()

    def test_detection_worker_processes_frames_and_activates_event_window(self) -> None:
        fake_model = MagicMock()
        fake_model.predict.return_value = [
            make_fake_yolo_result([(0, 0.87, [1.0, 2.0, 30.0, 40.0])])
        ]

        with TemporaryDirectory() as tmp:
            db = DatabaseManager(Path(tmp) / "spycam.db")
            seg_id = db.create_recording_segment("/tmp/active.mp4", start_time=10.0)
            event_manager = DetectionEventManager(
                database=db,
                settings=RecordingSettings(post_detection_seconds=180),
                cooldown_seconds=1.0,
            )
            hub = FrameHub()

            with patch("spycam.detection.detector.YOLO", return_value=fake_model):
                detector = PersonDetector(DetectionSettings(sample_fps=10))
                worker = DetectionWorker(
                    detector=detector,
                    event_manager=event_manager,
                    frame_hub=hub,
                    segment_id_provider=lambda: seg_id,
                )
                worker.start()

                for _ in range(5):
                    hub.publish(np.zeros((64, 64, 3), dtype=np.uint8))
                    sleep(0.03)

                for _ in range(50):
                    if event_manager.is_detection_active:
                        break
                    sleep(0.01)

                worker.stop()
            hub.close()

            self.assertTrue(event_manager.is_detection_active)
            self.assertGreaterEqual(worker.frames_processed, 1)
            self.assertGreaterEqual(worker.detections_count, 1)
            events = db.get_detection_events()
            self.assertGreaterEqual(len(events), 1)
            self.assertEqual(events[0]["segment_id"], seg_id)
            self.assertEqual(events[0]["bbox_x1"], 1)


if __name__ == "__main__":
    unittest.main()
