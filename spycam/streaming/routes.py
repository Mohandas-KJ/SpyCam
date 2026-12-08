"""
SpyCam - Streaming & Web Interface Routes

Defines:
- GET  /       : Web UI (password login prompt when unauthenticated; live MJPEG view when authenticated)
- POST /login  : Verifies web password against system credential store and sets HttpOnly session cookie
- POST /logout : Clears session cookie
- GET  /stream : Authenticated MJPEG video stream consumed from FrameHub
"""

from collections.abc import Iterator
import logging
from threading import Event

import cv2
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from spycam.camera.frames import FrameHub
from spycam.streaming.security import (
    SESSION_COOKIE_NAME,
    SESSION_TTL_SECONDS,
    StreamingSecurity,
)
from spycam.utils.logger import get_logger


JPEG_QUALITY = 80
STREAM_BOUNDARY = "frame"


class LoginRequest(BaseModel):
    """JSON body for web UI password login."""

    password: str


_WEB_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>SpyCam Live Stream</title>
  <style>
    :root { color-scheme: dark; }
    body {
      margin: 0; font-family: system-ui, -apple-system, sans-serif;
      background: #0f1117; color: #e5e7eb; min-height: 100vh;
      display: flex; align-items: center; justify-content: center;
    }
    .card {
      background: #181b23; border: 1px solid #2a303c; border-radius: 12px;
      padding: 24px; width: min(92vw, 960px); box-shadow: 0 12px 32px rgba(0,0,0,0.4);
    }
    .login-box { max-width: 380px; }
    h1 { margin: 0 0 8px; font-size: 1.35rem; }
    p { margin: 0 0 16px; color: #9ca3af; font-size: 0.92rem; }
    label { display: block; margin-bottom: 6px; font-size: 0.88rem; color: #cbd5e1; }
    input[type="password"] {
      width: 100%; box-sizing: border-box; padding: 10px 12px; border-radius: 8px;
      border: 1px solid #374151; background: #0f1117; color: #f9fafb; font-size: 1rem;
      margin-bottom: 14px;
    }
    button {
      background: #2563eb; color: #fff; border: 0; border-radius: 8px;
      padding: 10px 16px; font-size: 0.95rem; font-weight: 600; cursor: pointer;
    }
    button:hover { background: #1d4ed8; }
    button.secondary { background: #374151; }
    button.secondary:hover { background: #4b5563; }
    .error { color: #f87171; margin-top: 10px; min-height: 1.2em; font-size: 0.9rem; }
    .header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px; }
    img.stream { width: 100%; height: auto; border-radius: 8px; background: #000; display: block; }
  </style>
</head>
<body>
  __BODY__
</body>
</html>
"""


def _render_login_page(is_configured: bool) -> str:
    notice = (
        "Enter the SpyCam web password configured via <code>sudo spycam web config</code>."
        if is_configured
        else "Web password is not configured yet. Run <code>sudo spycam web config</code> on the host."
    )
    body = f"""
    <div class="card login-box">
      <h1>SpyCam Web Access</h1>
      <p>{notice}</p>
      <form id="login-form">
        <label for="password">Password</label>
        <input id="password" name="password" type="password" autocomplete="current-password" required autofocus />
        <button type="submit">Unlock Stream</button>
        <div id="error" class="error"></div>
      </form>
    </div>
    <script>
      document.getElementById("login-form").addEventListener("submit", async (e) => {{
        e.preventDefault();
        const err = document.getElementById("error");
        err.textContent = "";
        const password = document.getElementById("password").value;
        try {{
          const res = await fetch("/login", {{
            method: "POST",
            headers: {{ "Content-Type": "application/json" }},
            body: JSON.stringify({{ password }})
          }});
          if (res.ok) {{
            window.location.reload();
            return;
          }}
          const data = await res.json().catch(() => ({{}}));
          err.textContent = data.detail || "Authentication failed.";
        }} catch (_err) {{
          err.textContent = "Unable to reach SpyCam server.";
        }}
      }});
    </script>
    """
    return _WEB_UI_HTML.replace("__BODY__", body)


def _render_stream_page() -> str:
    body = """
    <div class="card">
      <div class="header">
        <div>
          <h1>SpyCam Live Stream</h1>
          <p style="margin:0;">Authenticated session active</p>
        </div>
        <button id="logout-btn" class="secondary" type="button">Log Out</button>
      </div>
      <img class="stream" src="/stream" alt="SpyCam live video feed" />
    </div>
    <script>
      document.getElementById("logout-btn").addEventListener("click", async () => {
        await fetch("/logout", { method: "POST" });
        window.location.reload();
      });
    </script>
    """
    return _WEB_UI_HTML.replace("__BODY__", body)


class StreamingRoutes:
    """Creates authenticated web UI and MJPEG streaming routes for SpyCam."""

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
        """Register web UI, login/logout, and MJPEG streaming endpoints."""
        self.router.add_api_route(
            "/",
            self.index_page,
            methods=["GET"],
            response_class=HTMLResponse,
            name="web_interface",
        )
        self.router.add_api_route(
            "/login",
            self.login,
            methods=["POST"],
            name="web_login",
        )
        self.router.add_api_route(
            "/logout",
            self.logout,
            methods=["POST"],
            name="web_logout",
        )
        self.router.add_api_route(
            "/stream",
            self.stream_video,
            methods=["GET"],
            response_class=StreamingResponse,
            dependencies=[Depends(self.security.require_auth)],
            name="live_video_stream",
        )

    async def index_page(self, request: Request) -> HTMLResponse:
        """Serve the SpyCam login prompt or live stream view."""
        if self.security.is_request_authenticated(request):
            return HTMLResponse(
                content=_render_stream_page(),
                headers={"Cache-Control": "no-store"},
            )
        return HTMLResponse(
            content=_render_login_page(self.security.is_configured),
            headers={"Cache-Control": "no-store"},
        )

    async def login(self, payload: LoginRequest) -> JSONResponse:
        """Verify password against the system store and issue an HttpOnly session cookie."""
        if not self.security.is_configured:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Web password is not configured. Run 'sudo spycam web config'.",
            )

        if not self.security.verify_token(payload.password):
            self.logger.warning("Rejected invalid web login attempt.")
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid password.",
            )

        session_id = self.security.create_session()
        response = JSONResponse({"status": "authenticated"})
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=session_id,
            httponly=True,
            samesite="strict",
            max_age=SESSION_TTL_SECONDS,
            path="/",
        )
        self.logger.info("Web UI login succeeded.")
        return response

    async def logout(self, request: Request) -> JSONResponse:
        """Revoke the active web session and clear the session cookie."""
        session_id = request.cookies.get(SESSION_COOKIE_NAME)
        self.security.revoke_session(session_id)
        response = JSONResponse({"status": "logged_out"})
        response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
        return response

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
