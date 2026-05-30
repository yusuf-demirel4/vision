"""
detector.py — YOLO detection wrapper.

Wraps Ultralytics YOLO inference and converts results to
Supervision Detections, filtering to relevant COCO classes only.
"""

import numpy as np
import supervision as sv
from ultralytics import YOLO

import config


class YOLODetector:
    """Thin wrapper around an Ultralytics YOLO model."""

    def __init__(
        self,
        model_path: str = config.YOLO_MODEL,
        conf: float = config.YOLO_CONF_THRESHOLD,
        classes: list = None,
    ):
        self.model = YOLO(model_path)
        self.conf = conf
        self.classes = classes if classes is not None else config.YOLO_CLASSES

    # ------------------------------------------------------------------
    def detect(self, frame: np.ndarray) -> sv.Detections:
        """
        Run YOLO on a single BGR frame.

        Returns:
            sv.Detections filtered to self.classes (person + sports ball).
        """
        results = self.model(frame, conf=self.conf, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(results)

        # Keep only the classes we care about
        if len(detections) > 0 and self.classes:
            mask = np.isin(detections.class_id, self.classes)
            detections = detections[mask]

        return detections
