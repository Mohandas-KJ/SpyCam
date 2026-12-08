"""Unit tests for FrameHub and FrameSubscription policies."""

from threading import Thread
import unittest

import numpy as np

from spycam.camera.frames import FrameHub, FrameHubError, FrameQueueOverflowError


def make_frame(value: int) -> np.ndarray:
    """Create a tiny distinguishable synthetic BGR frame."""
    return np.full((4, 4, 3), value, dtype=np.uint8)


class TestFrameHub(unittest.TestCase):
    """Validate ordered recording delivery, latest-frame consumers, and shutdown."""

    def test_recorder_receives_ordered_frames_without_drops(self) -> None:
        hub = FrameHub()
        recorder_sub = hub.subscribe("recorder", maxsize=8, drop_oldest=False)

        for i in range(1, 6):
            hub.publish(make_frame(i))

        received = []
        for _ in range(5):
            item = recorder_sub.get(timeout=0.5)
            self.assertIsNotNone(item)
            frame_id, frame = item
            received.append((frame_id, int(frame[0, 0, 0])))

        self.assertEqual(received, [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5)])
        stats = recorder_sub.stats()
        self.assertEqual(stats.delivered_count, 5)
        self.assertEqual(stats.dropped_count, 0)
        self.assertFalse(stats.overflowed)
        hub.close()

    def test_recorder_overflow_raises_explicit_error(self) -> None:
        hub = FrameHub()
        recorder_sub = hub.subscribe("recorder", maxsize=2, drop_oldest=False)

        hub.publish(make_frame(1))
        hub.publish(make_frame(2))
        hub.publish(make_frame(3))  # Overflows maxsize=2

        self.assertTrue(recorder_sub.has_overflowed)
        with self.assertRaises(FrameQueueOverflowError):
            recorder_sub.get(timeout=0.2)
        hub.close()

    def test_latest_frame_subscriber_drops_stale_frames(self) -> None:
        hub = FrameHub()
        stream_sub = hub.subscribe("stream", maxsize=1, drop_oldest=True)

        for i in range(1, 6):
            hub.publish(make_frame(i))

        item = stream_sub.get(timeout=0.5)
        self.assertIsNotNone(item)
        frame_id, frame = item
        self.assertEqual(frame_id, 5)
        self.assertEqual(int(frame[0, 0, 0]), 5)
        self.assertIsNone(stream_sub.get(timeout=0.05))
        self.assertEqual(stream_sub.stats().dropped_count, 4)
        hub.close()

    def test_publish_copies_frame_against_external_mutation(self) -> None:
        hub = FrameHub()
        sub = hub.subscribe("recorder", maxsize=2, drop_oldest=False)

        source = make_frame(42)
        hub.publish(source)
        source.fill(0)

        _, received = sub.get(timeout=0.5)
        self.assertEqual(int(received[0, 0, 0]), 42)
        hub.close()

    def test_close_wakes_blocked_consumers_and_rejects_new_publish(self) -> None:
        hub = FrameHub()
        sub = hub.subscribe("detector", maxsize=1, drop_oldest=True)
        results: list[object] = []

        def consumer() -> None:
            results.append(sub.get(timeout=5.0))

        thread = Thread(target=consumer)
        thread.start()
        hub.close()
        thread.join(timeout=2.0)

        self.assertFalse(thread.is_alive())
        self.assertEqual(results, [None])
        self.assertTrue(sub.is_closed)

        with self.assertRaises(FrameHubError):
            hub.publish(make_frame(1))

        with self.assertRaises(FrameHubError):
            hub.subscribe("late")

    def test_concurrent_publish_and_consume(self) -> None:
        hub = FrameHub()
        rec_sub = hub.subscribe("recorder", maxsize=200, drop_oldest=False)
        det_sub = hub.subscribe("detector", maxsize=1, drop_oldest=True)

        total_frames = 50
        consumed_rec: list[int] = []

        def consume_rec() -> None:
            while len(consumed_rec) < total_frames:
                item = rec_sub.get(timeout=1.0)
                if item is None:
                    break
                consumed_rec.append(item[0])

        t = Thread(target=consume_rec)
        t.start()
        for i in range(total_frames):
            hub.publish(make_frame(i % 250))
        t.join(timeout=3.0)

        self.assertEqual(consumed_rec, list(range(1, total_frames + 1)))
        latest = det_sub.get(timeout=0.5)
        self.assertIsNotNone(latest)
        hub.close()


if __name__ == "__main__":
    unittest.main()
