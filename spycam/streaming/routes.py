"""
SpyCam - Streaming & Web Interface Routes

Defines:
- GET  /                         : Web UI (login prompt or live MJPEG + recordings player)
- POST /login                    : Verifies password against system credential store
- POST /logout                   : Clears session cookie
- GET  /stream                   : Authenticated MJPEG video stream consumed from FrameHub
- GET  /api/recordings           : Authenticated list of recent recording segments
- GET  /recordings/{id}/video    : Authenticated MP4 file playback endpoint
"""

from collections.abc import Iterator
from datetime import datetime
import logging
from pathlib import Path
from threading import Event
from typing import Any

import cv2
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from spycam.camera.frames import FrameHub
from spycam.storage.database import DatabaseManager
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
      display: flex; align-items: center; justify-content: center; padding: 16px;
      box-sizing: border-box;
    }
    .card {
      background: #181b23; border: 1px solid #2a303c; border-radius: 12px;
      padding: 24px; width: min(94vw, 980px); box-shadow: 0 12px 32px rgba(0,0,0,0.4);
    }
    .login-box { max-width: 380px; }
    h1 { margin: 0 0 8px; font-size: 1.35rem; }
    h2 { margin: 20px 0 10px; font-size: 1.05rem; color: #cbd5e1; }
    p { margin: 0 0 16px; color: #9ca3af; font-size: 0.92rem; }
    label { display: block; margin-bottom: 6px; font-size: 0.88rem; color: #cbd5e1; }
    input[type="password"] {
      width: 100%; box-sizing: border-box; padding: 10px 12px; border-radius: 8px;
      border: 1px solid #374151; background: #0f1117; color: #f9fafb; font-size: 1rem;
      margin-bottom: 14px;
    }
    button {
      background: #2563eb; color: #fff; border: 0; border-radius: 8px;
      padding: 9px 14px; font-size: 0.9rem; font-weight: 600; cursor: pointer;
    }
    button:hover { background: #1d4ed8; }
    button.secondary { background: #374151; }
    button.secondary:hover { background: #4b5563; }
    .error { color: #f87171; margin-top: 10px; min-height: 1.2em; font-size: 0.9rem; }
    .header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px; gap: 12px; }
    img.stream, video.player {
      max-width: 100%; max-height: 75vh; width: auto; height: auto;
      margin: 0 auto; border-radius: 8px; background: #000; display: block; object-fit: contain;
    }
    .rec-list { list-style: none; padding: 0; margin: 10px 0 0; display: grid; gap: 8px; }
    .rec-item {
      display: flex; justify-content: space-between; align-items: center; gap: 10px;
      padding: 10px 12px; border-radius: 8px; background: #11141b; border: 1px solid #262c38;
      font-size: 0.88rem;
    }
    .rec-meta { color: #9ca3af; font-size: 0.82rem; }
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

      <div id="recordings-section" style="margin-top:20px;">
        <div class="header" style="margin-bottom:8px;">
          <h2 style="margin:0;">Saved Recordings</h2>
          <button id="refresh-rec-btn" class="secondary" type="button">Refresh</button>
        </div>
        <video id="rec-player" class="player" controls playsinline style="display:none; margin-bottom:12px;"></video>
        <ul id="rec-list" class="rec-list"></ul>
      </div>
    </div>
    <script>
      document.getElementById("logout-btn").addEventListener("click", async () => {
        await fetch("/logout", { method: "POST" });
        window.location.reload();
      });

      async function loadRecordings() {
        const list = document.getElementById("rec-list");
        const player = document.getElementById("rec-player");
        try {
          const res = await fetch("/api/recordings");
          if (!res.ok) { list.innerHTML = ""; return; }
          const items = await res.json();
          if (!items.length) {
            list.innerHTML = '<li class="rec-item"><span class="rec-meta">No saved recordings yet.</span></li>';
            return;
          }
          list.innerHTML = "";
          for (const item of items) {
            const li = document.createElement("li");
            li.className = "rec-item";
            const info = document.createElement("div");
            const dims = (item.width && item.height) ? ` · ${item.width}x${item.height}` : "";
            const mb = item.file_size_bytes ? ` · ${(item.file_size_bytes / (1024 * 1024)).toFixed(2)} MiB` : "";
            info.innerHTML = `<strong>${item.filename}</strong><div class="rec-meta">${item.started_at} · ${item.status}${dims}${mb}</div>`;
            li.appendChild(info);
            if (item.playable) {
              const btn = document.createElement("button");
              btn.type = "button";
              btn.textContent = "Play";
              btn.addEventListener("click", () => {
                player.src = `/recordings/${item.id}/video`;
                player.style.display = "block";
                player.play().catch(() => {});
              });
              li.appendChild(btn);
            }
            list.appendChild(li);
          }
        } catch (_err) {
          list.innerHTML = "";
        }
      }
      document.getElementById("refresh-rec-btn").addEventListener("click", loadRecordings);
      loadRecordings();
    </script>
    """
    return _WEB_UI_HTML.replace("__BODY__", body)


class StreamingRoutes:
    """Creates authenticated web UI and MJPEG streaming routes for SpyCam."""

    def __init__(
        self,
        frame_hub: FrameHub,
        security: StreamingSecurity,
        database: DatabaseManager | None = None,
        recordings_directory: Path | None = None,
        stop_event: Event | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.frame_hub = frame_hub
        self.security = security
        self.database = database
        self.recordings_directory = (
            recordings_directory.resolve() if recordings_directory is not None else None
        )
        self.stop_event = stop_event or Event()
        self.logger = logger or get_logger("streaming.routes")

        self.router = APIRouter()
        self._register_routes()

    def _register_routes(self) -> None:
        """Register web UI, login/logout, recordings, and MJPEG streaming endpoints."""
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
        self.router.add_api_route(
            "/api/recordings",
            self.list_recordings,
            methods=["GET"],
            dependencies=[Depends(self.security.require_auth)],
            name="list_recordings",
        )
        self.router.add_api_route(
            "/recordings/{segment_id}/video",
            self.get_recording_video,
            methods=["GET"],
            dependencies=[Depends(self.security.require_auth)],
            name="play_recording_video",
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

    async def list_recordings(self) -> list[dict[str, Any]]:
        """Return recent recording segments metadata for authenticated clients."""
        if self.database is None:
            return []

        rows = self.database.get_recording_segments(limit=25)
        items: list[dict[str, Any]] = []
        for row in rows:
            file_path = Path(row["file_path"])
            playable = row["status"] == "completed" and file_path.is_file()
            started_at = (
                datetime.fromtimestamp(row["start_time"])
                .astimezone()
                .strftime("%Y-%m-%d %H:%M:%S")
            )
            items.append(
                {
                    "id": row["id"],
                    "filename": file_path.name,
                    "status": row["status"],
                    "started_at": started_at,
                    "file_size_bytes": row["file_size_bytes"],
                    "width": row.get("width"),
                    "height": row.get("height"),
                    "playable": playable,
                }
            )
        return items

    async def get_recording_video(self, segment_id: int) -> FileResponse:
        """Serve a completed recording MP4 securely for in-browser playback."""
        if self.database is None:
            raise HTTPException(status_code=404, detail="Recordings database unavailable.")

        row = self.database.get_recording_segment(segment_id)
        if row is None or row["status"] != "completed":
            raise HTTPException(status_code=404, detail="Recording not found.")

        file_path = Path(row["file_path"]).resolve()
        if (
            self.recordings_directory is not None
            and not file_path.is_relative_to(self.recordings_directory)
        ):
            raise HTTPException(status_code=403, detail="Invalid recording path.")

        if not file_path.is_file():
            raise HTTPException(status_code=404, detail="Recording file missing.")

        return FileResponse(
            path=file_path,
            media_type="video/mp4",
            filename=file_path.name,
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
    database: DatabaseManager | None = None,
    recordings_directory: Path | None = None,
    stop_event: Event | None = None,
    logger: logging.Logger | None = None,
) -> APIRouter:
    """Create and return SpyCam's streaming APIRouter."""
    routes = StreamingRoutes(
        frame_hub=frame_hub,
        security=security,
        database=database,
        recordings_directory=recordings_directory,
        stop_event=stop_event,
        logger=logger,
    )
    return routes.router
