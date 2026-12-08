"""Unit tests for StorageManager initialization, disk checks, and retention cleanup."""

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from spycam.config.settings import StorageSettings
from spycam.storage.database import DatabaseManager
from spycam.storage.manager import StorageError, StorageManager


class TestStorageManager(unittest.TestCase):
    """Validate storage directories, disk checks, and safe retention cleanup."""

    def test_cleanup_only_deletes_expired_spycam_mp4_and_syncs_db(self) -> None:
        with TemporaryDirectory() as tmp:
            base = Path(tmp) / "storage"
            settings = StorageSettings(
                directory=base,
                retention_days=7,
                minimum_free_space_gb=0.0,
            )
            storage = StorageManager(settings)
            storage.initialize()
            db = DatabaseManager(base / "spycam.db")

            old_mp4 = storage.recordings_directory / "spycam_20200101_000000_000000.mp4"
            fresh_mp4 = storage.recordings_directory / "spycam_20990101_000000_000000.mp4"
            unrelated = storage.recordings_directory / "notes.txt"
            old_mp4.write_bytes(b"old")
            fresh_mp4.write_bytes(b"fresh")
            unrelated.write_bytes(b"keep")

            old_ts = (datetime.now(timezone.utc) - timedelta(days=10)).timestamp()
            os.utime(old_mp4, (old_ts, old_ts))
            os.utime(unrelated, (old_ts, old_ts))

            seg_old = db.create_recording_segment(old_mp4, start_time=old_ts)
            db.complete_recording_segment(seg_old, file_size_bytes=3, end_time=old_ts + 5)
            seg_fresh = db.create_recording_segment(fresh_mp4, start_time=1000.0)
            db.complete_recording_segment(seg_fresh, file_size_bytes=5, end_time=1005.0)
            event_id = db.add_detection_event(confidence=0.9, segment_id=seg_old)

            deleted = storage.cleanup_old_recordings(database=db)

            self.assertEqual(deleted, 1)
            self.assertFalse(old_mp4.exists())
            self.assertTrue(fresh_mp4.exists())
            self.assertTrue(unrelated.exists())

            segments = db.get_recording_segments()
            self.assertEqual([s["id"] for s in segments], [seg_fresh])
            events = db.get_detection_events()
            self.assertEqual(events[0]["id"], event_id)
            self.assertIsNone(events[0]["segment_id"])

    def test_insufficient_disk_space_raises_storage_error(self) -> None:
        with TemporaryDirectory() as tmp:
            settings = StorageSettings(
                directory=Path(tmp),
                minimum_free_space_gb=1_000_000.0,
            )
            storage = StorageManager(settings)
            storage.initialize()
            with self.assertRaises(StorageError):
                storage.ensure_minimum_free_space()


if __name__ == "__main__":
    unittest.main()
