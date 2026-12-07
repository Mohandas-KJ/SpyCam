
"""
SpyCam - Storage Manager

Manages recording directories, monitors available disk space,
and removes recordings that exceed the configured retention period.
"""

import logging
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

from spycam.config.settings import StorageSettings
from spycam.utils.logger import get_logger


class StorageError(Exception):
    """Raised when a storage operation fails."""


class StorageManager:
    """Manages SpyCam's local storage."""

    def __init__(
        self,
        settings: StorageSettings,
        logger: logging.Logger | None = None,
    ) -> None:
        self.settings = settings
        self.logger = logger or get_logger("storage")

        self.base_directory = Path(settings.directory).expanduser()
        self.recordings_directory = self.base_directory / "recordings"
        self.logs_directory = self.base_directory / "logs"

    def initialize(self) -> None:
        """Create the required SpyCam storage directories."""

        try:
            self.base_directory.mkdir(parents=True, exist_ok=True)
            self.recordings_directory.mkdir(exist_ok=True)
            self.logs_directory.mkdir(exist_ok=True)

            self.logger.info(
                "Storage initialized: %s",
                self.base_directory,
            )

        except OSError as exc:
            raise StorageError(
                f"Unable to initialize storage: {exc}"
            ) from exc

    def get_free_space_gb(self) -> float:
        """Return available disk space in GiB."""

        try:
            usage = shutil.disk_usage(self.base_directory)
            return usage.free / (1024 ** 3)

        except OSError as exc:
            raise StorageError(
                f"Unable to check available disk space: {exc}"
            ) from exc

    def has_minimum_free_space(self) -> bool:
        """Check whether available space meets the configured minimum."""

        free_space = self.get_free_space_gb()

        return free_space >= self.settings.minimum_free_space_gb

    def ensure_minimum_free_space(self) -> None:
        """
        Verify that enough disk space is available.

        Raises:
            StorageError: If available space is below the configured minimum.
        """

        free_space = self.get_free_space_gb()
        minimum = self.settings.minimum_free_space_gb

        if free_space < minimum:
            raise StorageError(
                f"Insufficient disk space. "
                f"Available: {free_space:.2f} GiB; "
                f"Required minimum: {minimum:.2f} GiB."
            )

    def cleanup_old_recordings(self) -> int:
        """
        Delete recordings older than the configured retention period.

        Only regular files inside the managed recordings directory
        are considered. Symbolic links and files outside that directory
        are never followed or deleted.

        A retention period of zero disables automatic deletion.

        Returns:
            Number of deleted recording files.
        """

        retention_days = self.settings.retention_days

        if retention_days == 0:
            self.logger.info(
                "Recording retention cleanup is disabled."
            )
            return 0

        if not self.recordings_directory.is_dir():
            return 0

        cutoff = datetime.now(timezone.utc) - timedelta(
            days=retention_days
        )

        deleted_count = 0

        try:
            for file_path in self.recordings_directory.rglob("*"):
                if file_path.is_symlink() or not file_path.is_file():
                    continue

                try:
                    modified_at = datetime.fromtimestamp(
                        file_path.stat().st_mtime,
                        tz=timezone.utc,
                    )

                    if modified_at < cutoff:
                        file_path.unlink()
                        deleted_count += 1

                        self.logger.info(
                            "Deleted expired recording: %s",
                            file_path,
                        )

                except OSError as exc:
                    self.logger.warning(
                        "Could not process recording %s: %s",
                        file_path,
                        exc,
                    )

            # Remove empty directories left behind by deleted recordings.
            directories = sorted(
                (
                    path
                    for path in self.recordings_directory.rglob("*")
                    if path.is_dir() and not path.is_symlink()
                ),
                key=lambda path: len(path.parts),
                reverse=True,
            )

            for directory in directories:
                try:
                    directory.rmdir()
                except OSError:
                    pass

            self.logger.info(
                "Retention cleanup completed. Files deleted: %s",
                deleted_count,
            )

            return deleted_count

        except OSError as exc:
            raise StorageError(
                f"Recording cleanup failed: {exc}"
            ) from exc
