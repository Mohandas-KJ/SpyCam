"""
SpyCam - Command Line Interface

Defines operational CLI commands connected to SpyCamRuntime,
CameraManager, web credential configuration, and the SQLite database.
"""

from datetime import datetime, timezone
import getpass
import json
import os
from pathlib import Path
from typing import Any

import httpx
import typer

from spycam import __version__
from spycam.camera.manager import CameraError, CameraManager
from spycam.config.settings import Settings, load_settings
from spycam.storage.database import DatabaseError, DatabaseManager
from spycam.streaming.credentials import (
    CredentialStoreError,
    MINIMUM_PASSWORD_LENGTH,
    WebCredentialStore,
    detect_platform_valet,
)

RUNTIME_STATE_FILENAME = "runtime.json"


app = typer.Typer(
    name="spycam",
    help="SpyCam - Linux webcam monitoring, detection-triggered recording, and streaming.",
    add_completion=True,
    no_args_is_help=True,
)
web_app = typer.Typer(
    help="Configure SpyCam web streaming authentication.",
    no_args_is_help=True,
)
app.add_typer(web_app, name="web")


def _load_cli_settings(config: Path | None) -> Settings:
    try:
        return load_settings(config)
    except (FileNotFoundError, ValueError) as exc:
        typer.secho(f"Configuration error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


def _format_timestamp(ts: float | None) -> str:
    if ts is None:
        return "-"
    return (
        datetime.fromtimestamp(ts)
        .astimezone()
        .strftime("%Y-%m-%d %H:%M:%S %Z")
    )


def _is_pid_running(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _read_runtime_state(base_dir: Path) -> dict[str, Any] | None:
    state_path = base_dir / RUNTIME_STATE_FILENAME
    if not state_path.exists():
        return None
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and _is_pid_running(int(data.get("pid", 0))):
            return data
    except (OSError, ValueError, TypeError):
        pass
    return None


@app.callback()
def main() -> None:
    """SpyCam: Webcam monitoring, detection-triggered recording, and streaming."""


@app.command()
def version() -> None:
    """Display SpyCam version information."""
    typer.echo(f"SpyCam v{__version__}")


@web_app.command("config")
def web_config() -> None:
    """
    Configure the SpyCam web interface password (requires sudo / root).

    Detects the host platform and available system valet service,
    prompts for a new password with confirmation like passwd, and saves
    a salted scrypt credential record in the Linux system store.
    """
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        typer.secho(
            "Permission denied: run with sudo (e.g. 'sudo spycam web config').",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    valet = detect_platform_valet()
    typer.echo(f"Detected platform: {valet.platform}")
    typer.echo(f"Detected valet service: {valet.service_name}")
    typer.echo(f"Credential store: {valet.store_path}")

    for _ in range(3):
        password = getpass.getpass("New web password: ")
        if len(password) < MINIMUM_PASSWORD_LENGTH:
            typer.secho(
                f"Password must be at least {MINIMUM_PASSWORD_LENGTH} characters.",
                fg=typer.colors.YELLOW,
                err=True,
            )
            continue

        confirm = getpass.getpass("Retype new web password: ")
        if password != confirm:
            typer.secho(
                "Sorry, passwords do not match.",
                fg=typer.colors.YELLOW,
                err=True,
            )
            continue

        try:
            store = WebCredentialStore(valet.store_path)
            store.set_password(password)
        except (ValueError, CredentialStoreError) as exc:
            typer.secho(f"Error saving web password: {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1) from exc

        typer.echo("spycam: web password updated successfully.")
        return

    typer.secho(
        "spycam: password unchanged after maximum attempts.",
        fg=typer.colors.RED,
        err=True,
    )
    raise typer.Exit(code=1)


@app.command()
def start(
    config: Path | None = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to a SpyCam YAML configuration file.",
    ),
    allow_remote: bool = typer.Option(
        True,
        "--allow-remote/--local-only",
        help="Allow streaming on non-loopback host addresses such as 0.0.0.0.",
    ),
) -> None:
    """Start SpyCam in the foreground (Ctrl+C to stop)."""
    from spycam.runtime import SpyCamRuntime, SpyCamRuntimeError

    settings = _load_cli_settings(config)
    runtime = SpyCamRuntime(settings=settings, allow_remote=allow_remote)

    try:
        runtime.start()
    except SpyCamRuntimeError as exc:
        typer.secho(f"Failed to start SpyCam: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    typer.echo("SpyCam is running. Press Ctrl+C to stop.")
    if settings.streaming.enabled:
        typer.echo(
            f"Web interface: http://{settings.streaming.host}:{settings.streaming.port}/"
        )
        if runtime.streaming_security and not runtime.streaming_security.is_configured:
            typer.secho(
                "WARNING: Web password is not set. Run 'sudo spycam web config' to unlock streaming.",
                fg=typer.colors.YELLOW,
            )

    runtime.run_forever()

    if runtime.fatal_error:
        typer.secho(
            f"SpyCam stopped due to error: {runtime.fatal_error}",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    typer.echo("SpyCam stopped cleanly.")


@app.command()
def status(
    config: Path | None = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to a SpyCam YAML configuration file.",
    ),
) -> None:
    """Display live runtime state (if running) and stored database summary."""
    settings = _load_cli_settings(config)
    base_dir = settings.storage.directory
    db_path = base_dir / "spycam.db"

    state = _read_runtime_state(base_dir)
    health_data: dict[str, Any] | None = None

    if settings.streaming.enabled:
        probe_host = (
            "127.0.0.1"
            if settings.streaming.host in ("0.0.0.0", "::")
            else settings.streaming.host
        )
        health_url = f"http://{probe_host}:{settings.streaming.port}/health"
        try:
            response = httpx.get(health_url, timeout=1.0)
            if response.status_code == 200:
                health_data = response.json()
        except httpx.HTTPError:
            health_data = None

    if state is not None or health_data is not None:
        pid = state.get("pid") if state else "unknown"
        typer.echo(f"SpyCam process: Running (PID {pid})")
    else:
        typer.echo("SpyCam process: Stopped")

    if health_data:
        typer.echo(f"Camera open: {health_data.get('camera_open', False)}")
        typer.echo(f"Frames captured: {health_data.get('frames_captured', 0)}")
        typer.echo(
            f"Recording active: {health_data.get('recording_active', False)} "
            f"(segment_id={health_data.get('active_segment_id')})"
        )
        typer.echo(
            f"Detection window active: {health_data.get('detection_window_active', False)} "
            f"({health_data.get('detection_seconds_remaining', 0.0)}s remaining)"
        )
        typer.echo(
            f"Streaming auth configured: {health_data.get('auth_configured', False)}"
        )

    typer.echo(f"Storage directory: {base_dir}")

    if not db_path.exists():
        typer.echo("Database: Not initialized yet")
        return

    try:
        db = DatabaseManager(db_path)
        segments = db.get_recording_segments(limit=1000)
        events = db.get_detection_events(limit=1000)
        completed = sum(1 for s in segments if s["status"] == "completed")
        failed = sum(1 for s in segments if s["status"] == "failed")
        latest_event = _format_timestamp(events[0]["detected_at"]) if events else "None"
        typer.echo(
            f"Recordings: {len(segments)} total ({completed} completed, {failed} failed)"
        )
        typer.echo(f"Detection events: {len(events)} total (latest: {latest_event})")
    except DatabaseError as exc:
        typer.secho(f"Database error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


@app.command()
def camera(
    config: Path | None = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to a SpyCam YAML configuration file.",
    ),
) -> None:
    """Inspect configured camera settings and test webcam accessibility."""
    settings = _load_cli_settings(config)
    manager = CameraManager(settings.camera)

    typer.echo(
        f"Configured camera: device={settings.camera.device}, "
        f"resolution={settings.camera.resolution}, fps={settings.camera.fps}, "
        f"rotate={settings.camera.rotate}"
    )

    try:
        with manager:
            ok, frame = manager.read()
            width, height = manager.actual_resolution
            typer.echo(
                f"Camera opened: {width}x{height} @ {manager.actual_fps:.2f} FPS"
            )
            if not ok or frame is None:
                typer.secho(
                    "Camera opened, but failed to read a test frame.",
                    fg=typer.colors.YELLOW,
                    err=True,
                )
                raise typer.Exit(code=1)
            typer.echo(f"Test frame captured: shape={frame.shape}")
    except CameraError as exc:
        typer.secho(f"Camera error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


@app.command()
def events(
    config: Path | None = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to a SpyCam YAML configuration file.",
    ),
    limit: int = typer.Option(
        20,
        "--limit",
        "-n",
        min=1,
        max=500,
        help="Maximum number of recent detection events to show.",
    ),
) -> None:
    """List recent person-detection events from SQLite."""
    settings = _load_cli_settings(config)
    db_path = settings.storage.directory / "spycam.db"

    if not db_path.exists():
        typer.echo("No detection events recorded yet (database does not exist).")
        return

    try:
        db = DatabaseManager(db_path)
        rows = db.get_detection_events(limit=limit)
    except DatabaseError as exc:
        typer.secho(f"Database error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    if not rows:
        typer.echo("No detection events found.")
        return

    for row in rows:
        bbox = (
            f"({row['bbox_x1']},{row['bbox_y1']},{row['bbox_x2']},{row['bbox_y2']})"
            if row.get("bbox_x1") is not None
            else "-"
        )
        typer.echo(
            f"[{row['id']}] {_format_timestamp(row['detected_at'])} | "
            f"{row['label']} conf={row['confidence']:.2f} | "
            f"bbox={bbox} | segment_id={row['segment_id']}"
        )


@app.command()
def recordings(
    config: Path | None = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to a SpyCam YAML configuration file.",
    ),
    limit: int = typer.Option(
        20,
        "--limit",
        "-n",
        min=1,
        max=500,
        help="Maximum number of recent recording segments to show.",
    ),
) -> None:
    """List recording segments and their status from SQLite."""
    settings = _load_cli_settings(config)
    db_path = settings.storage.directory / "spycam.db"

    if not db_path.exists():
        typer.echo("No recordings found yet (database does not exist).")
        return

    try:
        db = DatabaseManager(db_path)
        rows = db.get_recording_segments(limit=limit)
    except DatabaseError as exc:
        typer.secho(f"Database error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    if not rows:
        typer.echo("No recording segments found.")
        return

    for row in rows:
        size_mb = (
            f"{row['file_size_bytes'] / (1024 * 1024):.2f} MiB"
            if row["file_size_bytes"] is not None
            else "-"
        )
        dims = (
            f"{row['width']}x{row['height']}"
            if row.get("width") and row.get("height")
            else "-"
        )
        typer.echo(
            f"[{row['id']}] {row['status']} | {_format_timestamp(row['start_time'])} | "
            f"{dims} | {size_mb} | {row['file_path']}"
        )


if __name__ == "__main__":
    app()
