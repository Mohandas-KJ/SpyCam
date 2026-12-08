"""
SpyCam - Streaming Server

Creates and runs the FastAPI + Uvicorn application for authenticated
live video streaming. Binds to localhost by default; remote binding
requires explicit opt-in and external TLS/firewall protections.
"""

from collections.abc import Callable
import ipaddress
import logging
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic, sleep
from typing import Any

import uvicorn
from fastapi import FastAPI

from spycam.camera.frames import FrameHub
from spycam.config.settings import StreamingSettings
from spycam.storage.database import DatabaseManager
from spycam.streaming.routes import create_streaming_router
from spycam.streaming.security import StreamingSecurity
from spycam.utils.logger import get_logger


class StreamingServerError(Exception):
    """Raised when the streaming server configuration or lifecycle fails."""


class StreamingServer:
    """Builds and manages SpyCam's FastAPI streaming server."""

    def __init__(
        self,
        settings: StreamingSettings,
        frame_hub: FrameHub,
        security: StreamingSecurity,
        allow_remote: bool = False,
        status_provider: Callable[[], dict[str, Any]] | None = None,
        database: DatabaseManager | None = None,
        recordings_directory: Path | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.settings = settings
        self.frame_hub = frame_hub
        self.security = security
        self.allow_remote = allow_remote
        self.status_provider = status_provider
        self.database = database
        self.recordings_directory = recordings_directory
        self.logger = logger or get_logger("streaming.server")

        self._stop_event = Event()
        self._lock = Lock()
        self._thread: Thread | None = None
        self._server: uvicorn.Server | None = None
        self._last_error: str | None = None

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
            description="Authenticated live webcam streaming for authorized monitoring.",
            version="0.1.0",
            docs_url=None,
            redoc_url=None,
        )

        application.include_router(
            create_streaming_router(
                frame_hub=self.frame_hub,
                security=self.security,
                database=self.database,
                recordings_directory=self.recordings_directory,
                stop_event=self._stop_event,
                logger=self.logger,
            )
        )

        @application.get("/health", tags=["System"])
        async def health_check() -> dict[str, Any]:
            """Return minimal server health and component status."""
            payload: dict[str, Any] = {
                "application": "SpyCam",
                "status": "running",
                "auth_configured": self.security.is_configured,
            }
            if self.status_provider is not None:
                payload.update(self.status_provider())
            return payload

        return application

    @property
    def is_running(self) -> bool:
        """Return True while the background Uvicorn server is running."""
        with self._lock:
            return (
                self._thread is not None
                and self._thread.is_alive()
                and self._server is not None
                and not self._stop_event.is_set()
            )

    @property
    def last_error(self) -> str | None:
        """Return the last server startup/runtime error, if any."""
        with self._lock:
            return self._last_error

    def _build_uvicorn_server(self) -> uvicorn.Server:
        config = uvicorn.Config(
            self.app,
            host=self.settings.host,
            port=self.settings.port,
            log_level="warning",
            access_log=False,
            timeout_graceful_shutdown=2,
        )
        return uvicorn.Server(config)

    def start(self, startup_timeout: float = 5.0) -> None:
        """Start Uvicorn in a background thread and wait until ready."""
        if not self.settings.enabled:
            self.logger.warning("Streaming is disabled in configuration.")
            return

        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise StreamingServerError("StreamingServer is already running.")

            self._stop_event.clear()
            self._last_error = None
            server = self._build_uvicorn_server()
            self._server = server

            def _serve() -> None:
                try:
                    server.run()
                except BaseException as exc:
                    with self._lock:
                        self._last_error = str(exc)
                    self.logger.exception("Streaming server exited with error.")

            thread = Thread(
                target=_serve,
                name="SpyCamStreaming",
                daemon=True,
            )
            self._thread = thread
            thread.start()

        deadline = monotonic() + startup_timeout
        while monotonic() < deadline:
            if server.started:
                self.logger.info(
                    "SpyCam streaming server listening at http://%s:%s",
                    self.settings.host,
                    self.settings.port,
                )
                return
            if not thread.is_alive():
                error = self.last_error or "Streaming server failed to bind socket."
                raise StreamingServerError(f"Unable to start streaming server: {error}")
            sleep(0.02)

        self.stop()
        raise StreamingServerError(
            "Timed out waiting for streaming server startup."
        )

    def stop(self, timeout: float = 5.0) -> None:
        """Signal Uvicorn to exit and wait for thread shutdown."""
        self._stop_event.set()
        with self._lock:
            server = self._server
            thread = self._thread

        if server is not None:
            server.should_exit = True

        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
            if thread.is_alive():
                if server is not None:
                    server.force_exit = True
                thread.join(timeout=1.0)

        with self._lock:
            self._server = None
            self._thread = None

        self.logger.info("Streaming server stopped.")

    def run(self) -> None:
        """Run the Uvicorn server in blocking mode."""
        if not self.settings.enabled:
            self.logger.warning("Streaming is disabled in configuration.")
            return

        self.logger.info(
            "Starting SpyCam streaming server at http://%s:%s",
            self.settings.host,
            self.settings.port,
        )
        server = self._build_uvicorn_server()
        with self._lock:
            self._server = server

        try:
            server.run()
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
    """Build a FastAPI application without starting the server."""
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
    """Create and run the SpyCam streaming server in blocking mode."""
    server = StreamingServer(
        settings=settings,
        frame_hub=frame_hub,
        security=security,
        allow_remote=allow_remote,
    )
    server.run()
