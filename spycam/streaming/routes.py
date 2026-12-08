
"""
SpyCam - Streaming Routes

Defines authenticated HTTP endpoints for live MJPEG video streaming.
Frames are consumed from the shared FrameHub; this module never
opens or directly controls the physical camera.
"""

import logging
from collections.abc import Iterator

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
        logger: logging.Logger | None = None,
    ) -> None:
        self.frame_hub = frame_hub
        self.security = security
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
            dependencies=[
                Depends(self.security.require_auth)
            ],
            name="live_video_stream",
        )

    def _generate_frames(self) -> Iterator[bytes]:
        """
        Generate multipart MJPEG frames from the shared FrameHub.

        Each connected client maintains its own frame ID.
        Only newly published frames are sent to that client.
        """

        last_frame_id = 0

        self.logger.info("A video stream client connected.")

        try:
            while not self.frame_hub.is_closed:
                result = self.frame_hub.wait_for_new_frame(
                    last_frame_id=last_frame_id,
                    timeout=5.0,
                )

                if result is None:
                    continue

                frame_id, frame = result
                last_frame_id = frame_id

                success, encoded_frame = cv2.imencode(
                    ".jpg",
                    frame,
                    [
                        cv2.IMWRITE_JPEG_QUALITY,
                        JPEG_QUALITY,
                    ],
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
            self.logger.info(
                "Video stream client disconnected."
            )
            raise

        except Exception:
            self.logger.exception(
                "An error occurred during video streaming."
            )
            raise

        finally:
            self.logger.info("Video stream generator stopped.")

    async def stream_video(self) -> StreamingResponse:
        """Return the authenticated live MJPEG video stream."""

        self.logger.info("Starting MJPEG video response.")

        return StreamingResponse(
            self._generate_frames(),
            media_type=(
                f"multipart/x-mixed-replace; boundary={STREAM_BOUNDARY}"
            ),
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate",
                "Pragma": "no-cache",
                "X-Content-Type-Options": "nosniff",
            },
        )


def create_streaming_router(
    frame_hub: FrameHub,
    security: StreamingSecurity,
    logger: logging.Logger | None = None,
) -> APIRouter:
    """
    Create and return SpyCam's streaming APIRouter.

    This factory allows the main application to inject
    the shared FrameHub and authentication component.
    """

    routes = StreamingRoutes(
        frame_hub=frame_hub,
        security=security,
        logger=logger,
    )

    return routes.router
