
"""
SpyCam - Logging Utility

Provides centralized logging with console output
and rotating log file support.
"""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


LOGGER_NAME = "spycam"

LOG_FORMAT = (
    "%(asctime)s | %(levelname)-8s | "
    "%(name)s | %(message)s"
)

DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

DEFAULT_LOG_DIR = Path.home() / "SpyCam" / "logs"


def setup_logger(
    log_dir: Path | str | None = None,
    level: int = logging.INFO,
    max_bytes: int = 5 * 1024 * 1024,
    backup_count: int = 5,
) -> logging.Logger:
    """
    Initialize and configure the SpyCam logger.

    Args:
        log_dir: Directory where log files are stored.
        level: Logging severity level.
        max_bytes: Maximum size of an individual log file.
        backup_count: Number of rotated log files to retain.

    Returns:
        Configured SpyCam logger instance.
    """

    logger = logging.getLogger(LOGGER_NAME)

    logger.setLevel(level)
    logger.propagate = False

    # Prevent duplicate handlers during repeated initialization.
    if logger.handlers:
        return logger

    directory = Path(log_dir) if log_dir else DEFAULT_LOG_DIR
    directory.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        fmt=LOG_FORMAT,
        datefmt=DATE_FORMAT,
    )

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)

    # Rotating file handler
    log_file = directory / "spycam.log"

    file_handler = RotatingFileHandler(
        filename=log_file,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )

    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    logger.info("SpyCam logging initialized.")

    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    """
    Retrieve a SpyCam logger or a named child logger.

    Args:
        name: Optional module name.

    Returns:
        Logger instance.
    """

    if name:
        return logging.getLogger(f"{LOGGER_NAME}.{name}")

    return logging.getLogger(LOGGER_NAME)
