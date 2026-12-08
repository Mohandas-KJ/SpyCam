"""
SpyCam - Shared Frame Distribution

Provides a thread-safe FrameHub and subscription primitives for
distributing camera frames to multiple consumers without opening the
physical camera multiple times.
"""

from collections import deque
from dataclasses import dataclass
import logging
from threading import Condition, Lock
from time import monotonic
from typing import Any

import numpy as np

from spycam.utils.logger import get_logger


class FrameHubError(RuntimeError):
    """Base error raised by FrameHub operations."""


class FrameQueueOverflowError(FrameHubError):
    """Raised when a non-dropping consumer falls behind its frame queue."""


@dataclass(frozen=True)
class SubscriptionStats:
    """Snapshot of a consumer subscription's frame delivery statistics."""

    consumer_name: str
    maxsize: int
    drop_oldest: bool
    pending_count: int
    received_count: int
    delivered_count: int
    dropped_count: int
    overflowed: bool
    closed: bool


class FrameSubscription:
    """Bounded per-consumer queue fed by a FrameHub."""

    def __init__(
        self,
        hub: "FrameHub",
        consumer_name: str,
        maxsize: int = 1,
        drop_oldest: bool = True,
    ) -> None:
        if not consumer_name.strip():
            raise ValueError("Consumer name must not be empty.")
        if maxsize < 1:
            raise ValueError("Subscription maxsize must be at least 1.")

        self._hub = hub
        self.consumer_name = consumer_name.strip()
        self.maxsize = maxsize
        self.drop_oldest = drop_oldest

        self._condition = Condition()
        self._queue: deque[tuple[int, np.ndarray]] = deque()
        self._closed = False
        self._overflowed = False

        self._received_count = 0
        self._delivered_count = 0
        self._dropped_count = 0

    def _push(self, frame_id: int, frame: np.ndarray) -> bool:
        """
        Enqueue a frame from FrameHub.

        Returns:
            True if enqueued normally (or oldest dropped when drop_oldest=True),
            False if a non-dropping consumer overflowed.
        """
        with self._condition:
            if self._closed:
                return False

            self._received_count += 1

            if len(self._queue) >= self.maxsize:
                if self.drop_oldest:
                    self._queue.popleft()
                    self._dropped_count += 1
                else:
                    self._dropped_count += 1
                    self._overflowed = True
                    self._condition.notify_all()
                    return False

            self._queue.append((frame_id, frame))
            self._condition.notify_all()
            return True

    def get(
        self,
        timeout: float | None = None,
    ) -> tuple[int, np.ndarray] | None:
        """
        Retrieve the next frame from this subscription.

        Raises:
            FrameQueueOverflowError: If a non-dropping queue overflowed.

        Returns:
            (frame_id, frame), or None if timed out or closed with no frames.
        """
        deadline = monotonic() + timeout if timeout is not None else None

        with self._condition:
            while not self._queue and not self._closed and not self._overflowed:
                if deadline is not None:
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        return None
                    self._condition.wait(timeout=remaining)
                else:
                    self._condition.wait()

            if self._overflowed:
                raise FrameQueueOverflowError(
                    f"Frame queue overflowed for consumer '{self.consumer_name}' "
                    f"(maxsize={self.maxsize})."
                )

            if not self._queue:
                return None

            frame_id, frame = self._queue.popleft()
            self._delivered_count += 1
            return frame_id, frame

    def close(self) -> None:
        """Close this subscription and wake any waiting consumer."""
        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._condition.notify_all()

    def unsubscribe(self) -> None:
        """Detach this subscription from its FrameHub and close it."""
        self._hub.unsubscribe(self)

    def stats(self) -> SubscriptionStats:
        """Return a thread-safe snapshot of subscription statistics."""
        with self._condition:
            return SubscriptionStats(
                consumer_name=self.consumer_name,
                maxsize=self.maxsize,
                drop_oldest=self.drop_oldest,
                pending_count=len(self._queue),
                received_count=self._received_count,
                delivered_count=self._delivered_count,
                dropped_count=self._dropped_count,
                overflowed=self._overflowed,
                closed=self._closed,
            )

    @property
    def is_closed(self) -> bool:
        """Return whether this subscription is closed."""
        with self._condition:
            return self._closed

    @property
    def has_overflowed(self) -> bool:
        """Return whether this subscription has suffered a queue overflow."""
        with self._condition:
            return self._overflowed

    def __enter__(self) -> "FrameSubscription":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        self.unsubscribe()
        return False


class FrameHub:
    """Thread-safe hub for distributing camera frames to multiple consumers."""

    def __init__(
        self,
        logger: logging.Logger | None = None,
    ) -> None:
        self.logger = logger or get_logger("frames")

        self._condition = Condition()
        self._sub_lock = Lock()
        self._subscriptions: list[FrameSubscription] = []

        self._frame: np.ndarray | None = None
        self._frame_id = 0
        self._closed = False

    def subscribe(
        self,
        consumer_name: str,
        maxsize: int = 1,
        drop_oldest: bool = True,
    ) -> FrameSubscription:
        """
        Register a new frame consumer subscription.

        Args:
            consumer_name: Human-readable consumer identifier for logs/stats.
            maxsize: Maximum frames buffered for this consumer.
            drop_oldest: If True, discard stale frames when full; if False,
                flag explicit FrameQueueOverflowError when full.
        """
        with self._condition:
            if self._closed:
                raise FrameHubError("Cannot subscribe to a closed FrameHub.")

            subscription = FrameSubscription(
                hub=self,
                consumer_name=consumer_name,
                maxsize=maxsize,
                drop_oldest=drop_oldest,
            )

            with self._sub_lock:
                self._subscriptions.append(subscription)

        self.logger.debug(
            "Registered FrameHub subscriber '%s' (maxsize=%d, drop_oldest=%s).",
            subscription.consumer_name,
            maxsize,
            drop_oldest,
        )
        return subscription

    def unsubscribe(self, subscription: FrameSubscription) -> None:
        """Remove and close a consumer subscription."""
        subscription.close()
        with self._sub_lock:
            if subscription in self._subscriptions:
                self._subscriptions.remove(subscription)
                self.logger.debug(
                    "Unregistered FrameHub subscriber '%s'.",
                    subscription.consumer_name,
                )

    def publish(self, frame: np.ndarray) -> int:
        """
        Publish a new frame to all active subscribers.

        A copy is created so subsequent mutations to the source buffer
        cannot corrupt queued frames.
        """
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("A valid, non-empty NumPy frame is required.")

        frame_copy = frame.copy()

        with self._condition:
            if self._closed:
                raise FrameHubError("FrameHub is closed.")

            self._frame = frame_copy
            self._frame_id += 1
            frame_id = self._frame_id
            self._condition.notify_all()

        with self._sub_lock:
            subscribers = list(self._subscriptions)

        for subscription in subscribers:
            ok = subscription._push(frame_id, frame_copy)
            if not ok and not subscription.is_closed:
                self.logger.error(
                    "Frame queue overflow for consumer '%s' (maxsize=%d).",
                    subscription.consumer_name,
                    subscription.maxsize,
                )

        return frame_id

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

        Kept for compatibility with latest-frame callers.
        """
        with self._condition:
            self._condition.wait_for(
                lambda: self._frame_id > last_frame_id or self._closed,
                timeout=timeout,
            )

            if self._closed or self._frame_id <= last_frame_id or self._frame is None:
                return None

            return self._frame_id, self._frame.copy()

    def close(self) -> None:
        """Close the hub, close all active subscriptions, and wake waiters."""
        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._condition.notify_all()

        with self._sub_lock:
            subscribers = list(self._subscriptions)
            self._subscriptions.clear()

        for subscription in subscribers:
            subscription.close()

        self.logger.info("FrameHub closed.")

    def get_stats(self) -> dict[str, Any]:
        """Return hub-level and per-subscriber statistics."""
        with self._condition:
            frame_id = self._frame_id
            closed = self._closed

        with self._sub_lock:
            subscribers = list(self._subscriptions)

        return {
            "latest_frame_id": frame_id,
            "is_closed": closed,
            "subscriber_count": len(subscribers),
            "subscribers": [sub.stats() for sub in subscribers],
        }

    @property
    def subscriber_count(self) -> int:
        """Return the number of active subscriptions."""
        with self._sub_lock:
            return len(self._subscriptions)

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
