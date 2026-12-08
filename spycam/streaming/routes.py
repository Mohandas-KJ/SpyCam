"""
SpyCam - Streaming Routes

Defines authenticated HTTP endpoints for live MJPEG video streaming.
Each client consumes latest frames via its own bounded FrameHub
subscription; this module never accesses the physical camera directly.
"""

from collections.abc import Iterator
import logging
from threading import Event

import cv2
from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from spycam.camera.frames import FrameHub
from spycam.streaming.security import StreamingSecurity
from spycam.utils.logger import get_logger


JPEG_QUALITY = 80
STREAM_BOUNDARY = "frame"


class StreamingRoutes:
    """Creates authenticated routes for SpyCam video streaming."""

    def __init__(
        self,
        frame_hub: FrameHub,
        security: StreamingSecurity,
        stop_event: Event | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.frame_hub = frame_hub
        self.security = security
        self.stop_event = stop_event or Event()
        self.logger = logger or get_logger("streaming.routes")

        self.router = APIRouter()
        self._register_routes()

    def _register_routes(self) -> None:
        """Register the streaming endpoints."""
        self.router.add_api_route(
            "/stream",
            self.stream_video,
            methods=["GET"],
            response_class=StreamingResponse,
            dependencies=[Depends(self.security.require_auth)],
            name="live_video_stream",
        )

    def _generate_frames(self) -> Iterator[bytes]:
        """
        Generate multipart MJPEG frames from a per-client FrameHub subscription.

        Uses maxsize=1, drop_oldest=True so slow clients never accumulate
        an unbounded backlog or stall other consumers.
        """
        if self.frame_hub.is_closed or self.stop_event.is_set():
            return

        subscription = self.frame_hub.subscribe(
            consumer_name="streaming",
            maxsize=1,
            drop_oldest=True,
        )
        self.logger.info("A video stream client connected.")

        try:
            while (
                not self.frame_hub.is_closed
                and not subscription.is_closed
                and not self.stop_event.is_set()
            ):
                item = subscription.get(timeout=0.5)
                if item is None:
                    continue

                frame_id, frame = item

                success, encoded_frame = cv2.imencode(
                    ".jpg",
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
                )

                if not success:
                    self.logger.warning(
                        "Unable to encode frame %s.",
                        frame_id,
                    )
                    continue

                jpeg_bytes = encoded_frame.tobytes()

                yield (
                    f"--{STREAM_BOUNDARY}\r\n"
                    "Content-Type: image/jpeg\r\n"
                    f"Content-Length: {len(jpeg_bytes)}\r\n"
                    "\r\n"
                ).encode("utf-8") + jpeg_bytes + b"\r\n"

        except GeneratorExit:
            self.logger.info("Video stream client disconnected.")
            raise

        except Exception:
            self.logger.exception("An error occurred during video streaming.")
            raise

        finally:
            subscription.unsubscribe()
            self.logger.info("Video stream generator stopped.")

    async def stream_video(self) -> StreamingResponse:
        """Return the authenticated live MJPEG video stream."""
        self.logger.info("Starting MJPEG video response.")

        return StreamingResponse(
            self._generate_frames(),
            media_type=f"multipart/x-mixed-replace; boundary={STREAM_BOUNDARY}",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate",
                "Pragma": "no-cache",
                "X-Content-Type-Options": "nosniff",
            },
        )


def create_streaming_router(
    frame_hub: FrameHub,
    security: StreamingSecurity,
    stop_event: Event | None = None,
    logger: logging.Logger | None = None,
) -> APIRouter:
    """Create and return SpyCam's streaming APIRouter."""
    routes = StreamingRoutes(
        frame_hub=frame_hub,
        security=security,
        stop_event=stop_event,
        logger=logger,
    )
    return routes.router
