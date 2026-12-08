
"""
SpyCam - Streaming Server

Creates and runs the FastAPI application for authenticated
live video streaming.

The server binds to localhost by default. Remote binding requires
an explicit opt-in and must be protected by firewall rules and
a secure HTTPS/TLS deployment.
"""

import ipaddress
import logging

import uvicorn
from fastapi import FastAPI

from spycam.camera.frames import FrameHub
from spycam.config.settings import StreamingSettings
from spycam.streaming.routes import create_streaming_router
from spycam.streaming.security import StreamingSecurity
from spycam.utils.logger import get_logger


class StreamingServerError(Exception):
    """Raised when the streaming server configuration is invalid."""


class StreamingServer:
    """Builds and runs SpyCam's FastAPI streaming server."""

    def __init__(
        self,
        settings: StreamingSettings,
        frame_hub: FrameHub,
        security: StreamingSecurity,
        allow_remote: bool = False,
        logger: logging.Logger | None = None,
    ) -> None:
        self.settings = settings
        self.frame_hub = frame_hub
        self.security = security
        self.allow_remote = allow_remote
        self.logger = logger or get_logger("streaming.server")

        self._validate_binding()

        self.app = self._create_app()

    def _validate_binding(self) -> None:
        """Prevent accidental exposure on external network interfaces."""

        host = self.settings.host.strip()

        if host.lower() == "localhost":
            return

        try:
            address = ipaddress.ip_address(host)
            is_loopback = address.is_loopback

        except ValueError:
            # Hostnames other than localhost are treated as remote.
            is_loopback = False

        if not is_loopback and not self.allow_remote:
            raise StreamingServerError(
                "Remote server binding is disabled. "
                "Use localhost or explicitly enable remote binding "
                "after configuring firewall and HTTPS/TLS protection."
            )

        if not is_loopback:
            self.logger.warning(
                "Remote binding enabled on %s. "
                "Ensure firewall restrictions and HTTPS/TLS "
                "protection are configured before allowing access.",
                host,
            )

    def _create_app(self) -> FastAPI:
        """Create the FastAPI application and register routes."""

        application = FastAPI(
            title="SpyCam",
            description=(
                "Authenticated live webcam streaming "
                "for authorized monitoring."
            ),
            version="0.1.0",
            docs_url=None,
            redoc_url=None,
        )

        application.include_router(
            create_streaming_router(
                frame_hub=self.frame_hub,
                security=self.security,
                logger=self.logger,
            )
        )

        @application.get("/health", tags=["System"])
        async def health_check() -> dict[str, str]:
            """Return a minimal server health response."""

            return {
                "application": "SpyCam",
                "status": "running",
            }

        return application

    def run(self) -> None:
        """Start the Uvicorn server."""

        if not self.settings.enabled:
            self.logger.warning(
                "Streaming is disabled in configuration."
            )
            return

        self.logger.info(
            "Starting SpyCam streaming server at http://%s:%s",
            self.settings.host,
            self.settings.port,
        )

        try:
            uvicorn.run(
                self.app,
                host=self.settings.host,
                port=self.settings.port,
                log_level="info",
                access_log=True,
            )

        except OSError as exc:
            raise StreamingServerError(
                f"Unable to start streaming server: {exc}"
            ) from exc


def create_streaming_app(
    settings: StreamingSettings,
    frame_hub: FrameHub,
    security: StreamingSecurity,
    allow_remote: bool = False,
) -> FastAPI:
    """
    Build a FastAPI application without starting the server.

    Useful for testing and for integration with the main application.
    """

    server = StreamingServer(
        settings=settings,
        frame_hub=frame_hub,
        security=security,
        allow_remote=allow_remote,
    )

    return server.app


def run_streaming_server(
    settings: StreamingSettings,
    frame_hub: FrameHub,
    security: StreamingSecurity,
    allow_remote: bool = False,
) -> None:
    """Create and run the SpyCam streaming server."""

    server = StreamingServer(
        settings=settings,
        frame_hub=frame_hub,
        security=security,
        allow_remote=allow_remote,
    )

    server.run()
