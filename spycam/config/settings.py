
"""
SpyCam - Configuration Settings

Centralized configuration management using Pydantic and PyYAML.
Loads, validates, and provides application settings.
"""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class BaseSettings(BaseModel):
    """Base configuration model."""

    model_config = ConfigDict(extra="forbid")


class CameraSettings(BaseSettings):
    """Webcam configuration."""

    device: int = Field(default=0, ge=0)
    resolution: str = "1920x1080"
    fps: int = Field(default=30, ge=1, le=120)

    @field_validator("resolution")
    @classmethod
    def validate_resolution(cls, value: str) -> str:
        """Validate WIDTHxHEIGHT resolution format."""
        parts = value.lower().split("x")

        if len(parts) != 2:
            raise ValueError("Resolution must use WIDTHxHEIGHT format.")

        try:
            width, height = map(int, parts)
        except ValueError as exc:
            raise ValueError("Resolution dimensions must be integers.") from exc

        if width <= 0 or height <= 0:
            raise ValueError("Resolution dimensions must be positive.")

        return f"{width}x{height}"


class DetectionSettings(BaseSettings):
    """Person detection configuration."""

    enabled: bool = True
    model: str = "yolov8n.pt"
    confidence: float = Field(default=0.65, ge=0.0, le=1.0)
    sample_fps: int = Field(default=5, ge=1, le=30)


class RecordingSettings(BaseSettings):
    """Continuous video recording configuration."""

    enabled: bool = True
    continuous: bool = True
    segment_seconds: int = Field(default=900, ge=60)
    post_detection_seconds: int = Field(default=180, ge=0)


class StorageSettings(BaseSettings):
    """Recording and event storage configuration."""

    directory: Path = Path.home() / "SpyCam"
    retention_days: int = Field(default=30, ge=0)
    minimum_free_space_gb: float = Field(default=2.0, ge=0)


class StreamingSettings(BaseSettings):
    """Remote streaming server configuration."""

    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = Field(default=8080, ge=1024, le=65535)
    authentication: bool = True
    access_networks: list[Literal["lan", "vpn"]] = Field(
        default_factory=lambda: ["lan", "vpn"]
    )


class Settings(BaseSettings):
    """Root SpyCam application configuration."""

    camera: CameraSettings = Field(default_factory=CameraSettings)
    detection: DetectionSettings = Field(default_factory=DetectionSettings)
    recording: RecordingSettings = Field(default_factory=RecordingSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    streaming: StreamingSettings = Field(default_factory=StreamingSettings)


def get_default_config_path() -> Path:
    """Return the config.yaml path in the project root."""
    return Path(__file__).resolve().parents[2] / "config.yaml"


def load_settings(config_path: Path | str | None = None) -> Settings:
    """
    Load and validate SpyCam configuration.

    If config.yaml does not exist, default settings are returned.
    Invalid YAML or configuration values raise an exception.
    """

    path = Path(config_path) if config_path else get_default_config_path()

    if not path.exists():
        return Settings()

    try:
        with path.open("r", encoding="utf-8") as config_file:
            data = yaml.safe_load(config_file) or {}

    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML configuration: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("Configuration root must be a YAML mapping.")

    return Settings.model_validate(data)
