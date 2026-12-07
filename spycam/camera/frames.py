
"""
SpyCam - Shared Frame Distribution

Provides a thread-safe mechanism for publishing and consuming
camera frames without opening the physical camera multiple times.
"""

import logging
from threading import Condition
from time import monotonic

import numpy as np

from spycam.utils.logger import get_logger


class FrameHub:
    """Thread-safe hub for distributing the latest camera frame."""

    def __init__(
        self,
        logger: logging.Logger | None = None,
    ) -> None:
        self.logger = logger or get_logger("frames")

        self._condition = Condition()
        self._frame: np.ndarray | None = None
        self._frame_id = 0
        self._closed = False

    def publish(self, frame: np.ndarray) -> int:
        """
        Publish a new frame to all consumers.

        A copy is stored to prevent external modifications
        from changing the shared frame.

        Returns:
            The published frame ID.
        """

        if frame is None or not isinstance(frame, np.ndarray):
            raise ValueError("A valid NumPy frame is required.")

        with self._condition:
            if self._closed:
                raise RuntimeError("FrameHub is closed.")

            self._frame = frame.copy()
            self._frame_id += 1

            self._condition.notify_all()

            return self._frame_id

    def get_latest(
        self,
        timeout: float | None = None,
    ) -> tuple[int, np.ndarray] | None:
        """
        Retrieve the latest published frame.

        Returns:
            (frame_id, frame), or None if no frame arrives
            before the timeout or the hub is closed.
        """

        with self._condition:
            if self._frame is None and not self._closed:
                self._condition.wait_for(
                    lambda: self._frame is not None or self._closed,
                    timeout=timeout,
                )

            if self._frame is None:
                return None

            return self._frame_id, self._frame.copy()

    def wait_for_new_frame(
        self,
        last_frame_id: int,
        timeout: float | None = None,
    ) -> tuple[int, np.ndarray] | None:
        """
        Wait until a frame newer than last_frame_id is published.

        Useful for consumers that process frames continuously.
        """

        deadline = (
            monotonic() + timeout
            if timeout is not None
            else None
        )

        with self._condition:
            self._condition.wait_for(
                lambda: self._frame_id > last_frame_id or self._closed,
                timeout=timeout,
            )

            if self._closed or self._frame_id <= last_frame_id:
                return None

            return self._frame_id, self._frame.copy()

    def close(self) -> None:
        """Close the hub and wake all waiting consumers."""

        with self._condition:
            if self._closed:
                return

            self._closed = True
            self._condition.notify_all()

            self.logger.info("FrameHub closed.")

    @property
    def latest_frame_id(self) -> int:
        """Return the ID of the latest published frame."""

        with self._condition:
            return self._frame_id

    @property
    def is_closed(self) -> bool:
        """Check whether the hub has been closed."""

        with self._condition:
            return self._closed
