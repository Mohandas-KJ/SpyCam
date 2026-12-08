"""Unit and integration tests for StreamingServer and MJPEG routes."""

import socket
from threading import Timer
import unittest

from fastapi.testclient import TestClient
import numpy as np

from spycam.camera.frames import FrameHub
from spycam.config.settings import StreamingSettings
from spycam.streaming.security import StreamingSecurity
from spycam.streaming.server import StreamingServer, StreamingServerError


VALID_TOKEN = "S" * 40


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class TestStreamingServer(unittest.TestCase):
    """Validate binding restrictions, /health endpoint, and authenticated MJPEG /stream."""

    def test_remote_binding_blocked_without_allow_remote(self) -> None:
        hub = FrameHub()
        security = StreamingSecurity(token=VALID_TOKEN)
        with self.assertRaises(StreamingServerError):
            StreamingServer(
                settings=StreamingSettings(host="0.0.0.0", port=8080),
                frame_hub=hub,
                security=security,
                allow_remote=False,
            )
        hub.close()

    def test_health_and_authenticated_mjpeg_stream(self) -> None:
        hub = FrameHub()
        security = StreamingSecurity(token=VALID_TOKEN)
        server = StreamingServer(
            settings=StreamingSettings(host="127.0.0.1", port=8080),
            frame_hub=hub,
            security=security,
            status_provider=lambda: {"frames_captured": 7},
        )
        client = TestClient(server.app)

        health = client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "running")
        self.assertEqual(health.json()["frames_captured"], 7)

        self.assertEqual(client.get("/stream").status_code, 401)

        def publish_and_close() -> None:
            frame = np.full((32, 32, 3), 120, dtype=np.uint8)
            hub.publish(frame)
            hub.publish(frame)
            Timer(0.15, hub.close).start()

        Timer(0.05, publish_and_close).start()
        resp = client.get(
            "/stream",
            headers={"Authorization": f"Bearer {VALID_TOKEN}"},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn("multipart/x-mixed-replace", resp.headers["content-type"])
        self.assertIn(b"--frame\r\nContent-Type: image/jpeg", resp.content)
        self.assertEqual(hub.subscriber_count, 0)

    def test_background_server_starts_and_stops_cleanly(self) -> None:
        hub = FrameHub()
        security = StreamingSecurity(token=VALID_TOKEN)
        port = find_free_port()
        server = StreamingServer(
            settings=StreamingSettings(host="127.0.0.1", port=port),
            frame_hub=hub,
            security=security,
        )
        server.start()
        self.assertTrue(server.is_running)
        server.stop()
        self.assertFalse(server.is_running)
        hub.close()


if __name__ == "__main__":
    unittest.main()
