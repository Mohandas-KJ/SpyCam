"""Unit tests for DatabaseManager schema, migrations, and bounding boxes."""

from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from spycam.storage.database import DatabaseManager


class TestDatabaseManager(unittest.TestCase):
    """Validate SQLite schema, bounding box persistence, and legacy migration."""

    def test_creates_tables_and_stores_detection_bounding_box(self) -> None:
        with TemporaryDirectory() as tmp:
            db = DatabaseManager(Path(tmp) / "spycam.db")

            segment_id = db.create_recording_segment(
                file_path="/tmp/seg1.mp4",
                start_time=1000.0,
            )
            event_id = db.add_detection_event(
                confidence=0.88,
                detected_at=1001.5,
                segment_id=segment_id,
                label="person",
                bounding_box=(10, 20, 110, 220),
            )
            db.complete_recording_segment(
                segment_id=segment_id,
                file_size_bytes=2048,
                end_time=1010.0,
            )

            events = db.get_detection_events(limit=10)
            self.assertEqual(len(events), 1)
            event = events[0]
            self.assertEqual(event["id"], event_id)
            self.assertEqual(event["segment_id"], segment_id)
            self.assertAlmostEqual(event["confidence"], 0.88)
            self.assertEqual(event["bbox_x1"], 10)
            self.assertEqual(event["bbox_y1"], 20)
            self.assertEqual(event["bbox_x2"], 110)
            self.assertEqual(event["bbox_y2"], 220)

            segments = db.get_recording_segments(limit=10)
            self.assertEqual(segments[0]["status"], "completed")
            self.assertEqual(segments[0]["file_size_bytes"], 2048)

    def test_migrates_existing_db_without_bbox_columns(self) -> None:
        with TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy.db"
            conn = sqlite3.connect(db_path)
            conn.execute(
                """
                CREATE TABLE recording_segments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_path TEXT NOT NULL,
                    start_time REAL NOT NULL,
                    end_time REAL,
                    file_size_bytes INTEGER,
                    status TEXT NOT NULL DEFAULT 'recording',
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE detection_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    segment_id INTEGER,
                    label TEXT NOT NULL DEFAULT 'person',
                    confidence REAL NOT NULL,
                    detected_at REAL NOT NULL
                )
                """
            )
            conn.commit()
            conn.close()

            db = DatabaseManager(db_path)
            event_id = db.add_detection_event(
                confidence=0.91,
                bounding_box=(1, 2, 3, 4),
            )
            events = db.get_detection_events()
            self.assertEqual(events[0]["id"], event_id)
            self.assertEqual(events[0]["bbox_x1"], 1)
            self.assertEqual(events[0]["bbox_y2"], 4)


if __name__ == "__main__":
    unittest.main()
