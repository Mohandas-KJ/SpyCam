"""
SpyCam - Configuration Settings

Centralized configuration management using Pydantic and PyYAML.
Loads, validates, and provides application settings.
"""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class BaseSettings(BaseModel):
    """Base configuration model."""

    model_config = ConfigDict(extra="forbid")


class CameraSettings(BaseSettings):
    """Webcam configuration."""

    device: int = Field(default=0, ge=0)
    resolution: str = "1280x720"
    fps: int = Field(default=30, ge=1, le=120)
    rotate: Literal[0, 90, 180, 270] = 0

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
    cooldown_seconds: float = Field(default=5.0, ge=0.0)

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        """Ensure the model name or path is non-empty."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("Detection model must not be empty.")
        return stripped


class RecordingSettings(BaseSettings):
    """Detection-triggered video recording configuration."""

    enabled: bool = True
    segment_seconds: int = Field(default=900, ge=1)
    post_detection_seconds: int = Field(default=180, ge=0)
    force_landscape: bool = True


class StorageSettings(BaseSettings):
    """Recording and event storage configuration."""

    directory: Path = Path.home() / "SpyCam"
    retention_days: int = Field(default=30, ge=0)
    minimum_free_space_gb: float = Field(default=2.0, ge=0)

    @field_validator("directory")
    @classmethod
    def expand_directory(cls, value: Path) -> Path:
        """Expand user home shortcuts and validate non-empty path."""
        text = str(value).strip()
        if not text:
            raise ValueError("Storage directory must not be empty.")
        return Path(text).expanduser()


class StreamingSettings(BaseSettings):
    """Authenticated web streaming server configuration."""

    enabled: bool = True
    host: str = "0.0.0.0"
    port: int = Field(default=8080, ge=1024, le=65535)

    @field_validator("host")
    @classmethod
    def validate_host(cls, value: str) -> str:
        """Ensure bind host is non-empty."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("Streaming host must not be empty.")
        return stripped


class Settings(BaseSettings):
    """Root SpyCam application configuration."""

    camera: CameraSettings = Field(default_factory=CameraSettings)
    detection: DetectionSettings = Field(default_factory=DetectionSettings)
    recording: RecordingSettings = Field(default_factory=RecordingSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    streaming: StreamingSettings = Field(default_factory=StreamingSettings)

    @model_validator(mode="after")
    def validate_cross_section_rules(self) -> "Settings":
        """Validate dependencies across configuration sections."""
        if self.recording.enabled and not self.detection.enabled:
            raise ValueError(
                "Detection must be enabled when detection-triggered recording is enabled."
            )
        return self


def get_default_config_path() -> Path:
    """
    Return the default config.yaml path.

    Prefers ./config.yaml in the current working directory when present,
    falling back to the repository root config.yaml.
    """
    cwd_config = Path.cwd() / "config.yaml"
    if cwd_config.exists():
        return cwd_config
    return Path(__file__).resolve().parents[2] / "config.yaml"


def load_settings(config_path: Path | str | None = None) -> Settings:
    """
    Load and validate SpyCam configuration.

    If an explicit config_path is given and does not exist, FileNotFoundError
    is raised. When no path is supplied and no default config.yaml exists,
    default settings are returned.
    """
    if config_path is not None:
        path = Path(config_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")
    else:
        path = get_default_config_path()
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
