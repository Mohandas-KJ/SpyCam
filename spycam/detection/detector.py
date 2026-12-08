
"""
SpyCam - Person Detection Engine

Uses YOLO to identify people in camera frames.
Returns detection labels, confidence scores, bounding boxes,
and timestamps for downstream event processing.
"""

import logging
from dataclasses import dataclass
from time import time

import numpy as np
from ultralytics import YOLO

from spycam.config.settings import DetectionSettings
from spycam.utils.logger import get_logger


class DetectionError(Exception):
    """Raised when person detection fails."""


@dataclass(frozen=True)
class Detection:
    """Represents a single detected object."""

    label: str
    confidence: float
    bounding_box: tuple[int, int, int, int]
    detected_at: float


class PersonDetector:
    """Performs YOLO-based person detection on video frames."""

    PERSON_CLASS_ID = 0

    def __init__(
        self,
        settings: DetectionSettings,
        logger: logging.Logger | None = None,
    ) -> None:
        self.settings = settings
        self.logger = logger or get_logger("detector")

        self._model: YOLO | None = None

    @property
    def is_loaded(self) -> bool:
        """Check whether the YOLO model has been loaded."""

        return self._model is not None

    def load(self) -> None:
        """Load the configured YOLO model."""

        if not self.settings.enabled:
            self.logger.info("Person detection is disabled.")
            return

        if self.is_loaded:
            self.logger.warning("YOLO model is already loaded.")
            return

        try:
            self.logger.info(
                "Loading YOLO model: %s",
                self.settings.model,
            )

            self._model = YOLO(self.settings.model)

            self.logger.info("YOLO model loaded successfully.")

        except Exception as exc:
            self._model = None

            raise DetectionError(
                f"Unable to load YOLO model: {exc}"
            ) from exc

    def detect(
        self,
        frame: np.ndarray,
    ) -> list[Detection]:
        """
        Detect people in a single video frame.

        Args:
            frame: OpenCV image represented as a NumPy array.

        Returns:
            A list of Detection objects.

        Only the COCO person class (class ID 0) is considered.
        """

        if not self.settings.enabled:
            return []

        if not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("A valid, non-empty NumPy frame is required.")

        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(
                "Expected a three-channel color image."
            )

        if not self.is_loaded:
            self.load()

        try:
            results = self._model.predict(
                source=frame,
                conf=self.settings.confidence,
                classes=[self.PERSON_CLASS_ID],
                verbose=False,
            )

            detections: list[Detection] = []
            detected_at = time()

            for result in results:
                if result.boxes is None:
                    continue

                for box in result.boxes:
                    class_id = int(box.cls[0].item())

                    if class_id != self.PERSON_CLASS_ID:
                        continue

                    confidence = float(box.conf[0].item())

                    coordinates = box.xyxy[0].tolist()

                    x1, y1, x2, y2 = map(
                        int,
                        coordinates,
                    )

                    detections.append(
                        Detection(
                            label="person",
                            confidence=confidence,
                            bounding_box=(x1, y1, x2, y2),
                            detected_at=detected_at,
                        )
                    )

            self.logger.debug(
                "Person detections in frame: %s",
                len(detections),
            )

            return detections

        except Exception as exc:
            raise DetectionError(
                f"Person detection failed: {exc}"
            ) from exc

    def unload(self) -> None:
        """Release the model reference."""

        if self._model is not None:
            self._model = None

            self.logger.info("YOLO model unloaded.")
