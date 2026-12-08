
"""
SpyCam - SQLite Database

Manages persistent metadata for recording segments
and person-detection events.
"""

import sqlite3
from contextlib import closing
from pathlib import Path
from time import time
from typing import Any

from spycam.utils.logger import get_logger


DEFAULT_DATABASE_PATH = Path.home() / "SpyCam" / "spycam.db"


class DatabaseError(Exception):
    """Raised when a database operation fails."""


class DatabaseManager:
    """Handles SpyCam's SQLite database operations."""

    def __init__(
        self,
        database_path: Path | str | None = None,
    ) -> None:
        self.database_path = (
            Path(database_path)
            if database_path
            else DEFAULT_DATABASE_PATH
        )

        self.logger = get_logger("database")

        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        """Create a configured SQLite connection."""

        connection = sqlite3.connect(
            self.database_path,
            timeout=10,
        )

        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")

        return connection

    def initialize(self) -> None:
        """Create database tables and indexes if necessary."""

        try:
            with closing(self._connect()) as connection:
                with connection:
                    connection.execute("PRAGMA journal_mode = WAL")

                    connection.execute(
                        """
                        CREATE TABLE IF NOT EXISTS recording_segments (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            file_path TEXT NOT NULL,
                            start_time REAL NOT NULL,
                            end_time REAL,
                            file_size_bytes INTEGER,
                            width INTEGER,
                            height INTEGER,
                            status TEXT NOT NULL DEFAULT 'recording'
                                CHECK(status IN ('recording', 'completed', 'failed')),
                            created_at REAL NOT NULL
                        )
                        """
                    )

                    self._ensure_recording_dimension_columns(connection)

                    connection.execute(
                        """
                        CREATE TABLE IF NOT EXISTS detection_events (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            segment_id INTEGER,
                            label TEXT NOT NULL DEFAULT 'person',
                            confidence REAL NOT NULL
                                CHECK(confidence >= 0 AND confidence <= 1),
                            bbox_x1 INTEGER,
                            bbox_y1 INTEGER,
                            bbox_x2 INTEGER,
                            bbox_y2 INTEGER,
                            detected_at REAL NOT NULL,
                            FOREIGN KEY(segment_id)
                                REFERENCES recording_segments(id)
                                ON DELETE SET NULL
                        )
                        """
                    )

                    self._ensure_detection_bbox_columns(connection)

                    connection.execute(
                        """
                        CREATE INDEX IF NOT EXISTS
                        idx_recording_start_time
                        ON recording_segments(start_time)
                        """
                    )

                    connection.execute(
                        """
                        CREATE INDEX IF NOT EXISTS
                        idx_detection_detected_at
                        ON detection_events(detected_at)
                        """
                    )

                    connection.execute(
                        """
                        CREATE INDEX IF NOT EXISTS
                        idx_detection_segment_id
                        ON detection_events(segment_id)
                        """
                    )

            self.logger.info(
                "Database initialized: %s",
                self.database_path,
            )

        except sqlite3.Error as exc:
            raise DatabaseError(
                f"Database initialization failed: {exc}"
            ) from exc

    @staticmethod
    def _ensure_recording_dimension_columns(connection: sqlite3.Connection) -> None:
        """Add width/height columns to existing recording_segments tables if missing."""
        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(recording_segments)").fetchall()
        }
        for column_name in ("width", "height"):
            if column_name not in columns:
                connection.execute(
                    f"ALTER TABLE recording_segments ADD COLUMN {column_name} INTEGER"
                )

    @staticmethod
    def _ensure_detection_bbox_columns(connection: sqlite3.Connection) -> None:
        """Add bounding-box columns to existing detection_events tables if missing."""
        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(detection_events)").fetchall()
        }
        for column_name in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"):
            if column_name not in columns:
                connection.execute(
                    f"ALTER TABLE detection_events ADD COLUMN {column_name} INTEGER"
                )

    def create_recording_segment(
        self,
        file_path: Path | str,
        start_time: float | None = None,
        width: int | None = None,
        height: int | None = None,
    ) -> int:
        """
        Register a new recording segment.

        Returns:
            ID of the created segment.
        """

        timestamp = start_time if start_time is not None else time()

        try:
            with closing(self._connect()) as connection:
                with connection:
                    cursor = connection.execute(
                        """
                        INSERT INTO recording_segments
                        (file_path, start_time, width, height, created_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (str(file_path), timestamp, width, height, time()),
                    )

                    return int(cursor.lastrowid)

        except sqlite3.Error as exc:
            raise DatabaseError(
                f"Unable to create recording segment: {exc}"
            ) from exc

    def complete_recording_segment(
        self,
        segment_id: int,
        file_size_bytes: int | None = None,
        end_time: float | None = None,
    ) -> None:
        """Mark a recording segment as completed."""

        if file_size_bytes is not None and file_size_bytes < 0:
            raise ValueError("File size cannot be negative.")

        timestamp = end_time if end_time is not None else time()

        try:
            with closing(self._connect()) as connection:
                with connection:
                    cursor = connection.execute(
                        """
                        UPDATE recording_segments
                        SET end_time = ?,
                            file_size_bytes = ?,
                            status = 'completed'
                        WHERE id = ?
                        """,
                        (timestamp, file_size_bytes, segment_id),
                    )

                    if cursor.rowcount == 0:
                        raise DatabaseError(
                            f"Recording segment {segment_id} not found."
                        )

        except sqlite3.Error as exc:
            raise DatabaseError(
                f"Unable to complete recording segment: {exc}"
            ) from exc

    def mark_recording_failed(self, segment_id: int) -> None:
        """Mark a recording segment as failed."""

        try:
            with closing(self._connect()) as connection:
                with connection:
                    cursor = connection.execute(
                        """
                        UPDATE recording_segments
                        SET status = 'failed',
                            end_time = ?
                        WHERE id = ?
                        """,
                        (time(), segment_id),
                    )

                    if cursor.rowcount == 0:
                        raise DatabaseError(
                            f"Recording segment {segment_id} not found."
                        )

        except sqlite3.Error as exc:
            raise DatabaseError(
                f"Unable to update recording status: {exc}"
            ) from exc

    def fail_stale_active_segments(self) -> int:
        """
        Mark any segments still in 'recording' status as 'failed'.

        Useful on application startup to recover from prior unclean exits.
        """
        try:
            with closing(self._connect()) as connection:
                with connection:
                    cursor = connection.execute(
                        """
                        UPDATE recording_segments
                        SET status = 'failed',
                            end_time = COALESCE(end_time, ?)
                        WHERE status = 'recording'
                        """,
                        (time(),),
                    )
                    return int(cursor.rowcount)
        except sqlite3.Error as exc:
            raise DatabaseError(
                f"Unable to recover stale recording segments: {exc}"
            ) from exc

    def delete_recording_segments_by_paths(
        self,
        file_paths: list[Path | str],
    ) -> int:
        """
        Delete recording segment metadata rows matching the given file paths.

        Detection events linked to deleted segments have segment_id set to NULL
        via the ON DELETE SET NULL foreign key constraint.
        """
        if not file_paths:
            return 0

        normalized = [str(path) for path in file_paths]
        placeholders = ", ".join("?" for _ in normalized)

        try:
            with closing(self._connect()) as connection:
                with connection:
                    cursor = connection.execute(
                        f"DELETE FROM recording_segments WHERE file_path IN ({placeholders})",
                        normalized,
                    )
                    return int(cursor.rowcount)
        except sqlite3.Error as exc:
            raise DatabaseError(
                f"Unable to delete expired recording metadata: {exc}"
            ) from exc

    def add_detection_event(
        self,
        confidence: float,
        detected_at: float | None = None,
        segment_id: int | None = None,
        label: str = "person",
        bounding_box: tuple[int, int, int, int] | None = None,
    ) -> int:
        """
        Store a detection event.

        Returns:
            ID of the created event.
        """

        if not 0.0 <= confidence <= 1.0:
            raise ValueError("Confidence must be between 0 and 1.")

        if not label.strip():
            raise ValueError("Detection label cannot be empty.")

        if bounding_box is not None and len(bounding_box) != 4:
            raise ValueError("Bounding box must contain 4 coordinates.")

        timestamp = detected_at if detected_at is not None else time()
        bbox_x1, bbox_y1, bbox_x2, bbox_y2 = (
            tuple(int(coord) for coord in bounding_box)
            if bounding_box is not None
            else (None, None, None, None)
        )

        try:
            with closing(self._connect()) as connection:
                with connection:
                    cursor = connection.execute(
                        """
                        INSERT INTO detection_events
                        (segment_id, label, confidence, bbox_x1, bbox_y1, bbox_x2, bbox_y2, detected_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            segment_id,
                            label.strip(),
                            confidence,
                            bbox_x1,
                            bbox_y1,
                            bbox_x2,
                            bbox_y2,
                            timestamp,
                        ),
                    )

                    return int(cursor.lastrowid)

        except sqlite3.Error as exc:
            raise DatabaseError(
                f"Unable to store detection event: {exc}"
            ) from exc

    def get_recording_segment(
        self,
        segment_id: int,
    ) -> dict[str, Any] | None:
        """Retrieve a single recording segment by ID."""
        try:
            with closing(self._connect()) as connection:
                row = connection.execute(
                    "SELECT * FROM recording_segments WHERE id = ?",
                    (segment_id,),
                ).fetchone()
                return dict(row) if row is not None else None
        except sqlite3.Error as exc:
            raise DatabaseError(
                f"Unable to retrieve recording segment {segment_id}: {exc}"
            ) from exc

    def get_recording_segments(
        self,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Retrieve recording segments, newest first."""

        if limit < 1:
            raise ValueError("Limit must be greater than zero.")

        try:
            with closing(self._connect()) as connection:
                rows = connection.execute(
                    """
                    SELECT *
                    FROM recording_segments
                    ORDER BY start_time DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()

                return [dict(row) for row in rows]

        except sqlite3.Error as exc:
            raise DatabaseError(
                f"Unable to retrieve recording segments: {exc}"
            ) from exc

    def get_detection_events(
        self,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Retrieve detection events, newest first."""

        if limit < 1:
            raise ValueError("Limit must be greater than zero.")

        try:
            with closing(self._connect()) as connection:
                rows = connection.execute(
                    """
                    SELECT *
                    FROM detection_events
                    ORDER BY detected_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()

                return [dict(row) for row in rows]

        except sqlite3.Error as exc:
            raise DatabaseError(
                f"Unable to retrieve detection events: {exc}"
            ) from exc
