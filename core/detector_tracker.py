"""
detector_tracker.py — Unified YOLO detection + BoT-SORT tracking.

Replaces the old separate detector.py + tracker.py pipeline.
Uses Ultralytics' built-in BoT-SORT tracker (with ReID) via
``model.track()`` so that appearance embeddings are leveraged
for stable identity assignment.

The ``track()`` method returns ``sv.Detections`` with ``.tracker_id``
already populated — no external tracker needed.
"""

from typing import Optional

import numpy as np
import supervision as sv
from ultralytics import YOLO

import config


class YOLODetectorTracker:
    """
    Unified YOLO detection + BoT-SORT tracking engine.

    Uses ``model.track()`` internally so that BoT-SORT's appearance
    embeddings and Global Motion Compensation are applied automatically.
    """

    def __init__(
        self,
        model_path: str = config.YOLO_MODEL,
        conf: float = config.YOLO_CONF_THRESHOLD,
        classes: list = None,
        tracker_yaml: str = None,
    ):
        self.model = YOLO(model_path)
        self.conf = conf
        self.classes = classes if classes is not None else config.YOLO_CLASSES
        self.tracker_yaml = tracker_yaml or config.TRACKER_YAML
        self._use_fp16 = config.USE_FP16 and config.DEVICE == "cuda"
        self._frame_count = 0

    # ------------------------------------------------------------------
    def detect(self, frame: np.ndarray) -> sv.Detections:
        """
        Run detection-only (no tracking) on a single frame.

        Use this for frame-0 target locking before the tracking loop
        begins, or any context where you need raw detections without
        tracker state.

        Returns:
            sv.Detections without tracker_id.
        """
        results = self.model(
            frame,
            conf=self.conf,
            verbose=False,
            half=self._use_fp16,
        )[0]
        detections = sv.Detections.from_ultralytics(results)

        # Filter to relevant classes
        if len(detections) > 0 and self.classes:
            mask = np.isin(detections.class_id, self.classes)
            detections = detections[mask]

        return detections

    # ------------------------------------------------------------------
    def track(self, frame: np.ndarray) -> sv.Detections:
        """
        Run detection + BoT-SORT tracking on a single frame.

        The YOLO model holds internal tracker state; ``persist=True``
        keeps IDs stable across consecutive calls.

        Returns:
            sv.Detections with .tracker_id populated by BoT-SORT.
        """
        self._frame_count += 1

        results = self.model.track(
            frame,
            conf=self.conf,
            classes=self.classes,
            tracker=self.tracker_yaml,
            persist=True,
            verbose=False,
            half=self._use_fp16,
        )[0]

        detections = sv.Detections.from_ultralytics(results)
        return detections

    # ------------------------------------------------------------------
    def track_first_frame(self, frame: np.ndarray) -> sv.Detections:
        """
        Run track on the very first frame.

        Identical to ``track()`` but resets tracker state first to
        ensure a clean start.  Returns detections with tracker_id.
        """
        self.reset()
        return self.track(frame)

    # ------------------------------------------------------------------
    def get_reid_embedding(
        self, frame: np.ndarray, target_bbox: np.ndarray
    ) -> Optional[np.ndarray]:
        """
        Extract the ReID appearance embedding for a specific bbox.

        This is used to capture a *reference embedding* of the target
        at lock time, which can later be compared for recovery.

        Args:
            frame: BGR numpy array.
            target_bbox: [x1, y1, x2, y2] of the target.

        Returns:
            Embedding vector (np.ndarray), or None if extraction fails.
        """
        try:
            # Crop the target region and run a forward pass to get features
            x1, y1, x2, y2 = map(int, target_bbox)
            x1, y1 = max(0, x1), max(0, y1)
            x2 = min(frame.shape[1], x2)
            y2 = min(frame.shape[0], y2)

            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                return None

            # Use the model's internal predict to extract features
            # BoT-SORT with ReID stores embeddings internally;
            # we approximate by running inference on the crop
            results = self.model(
                crop,
                conf=0.1,
                verbose=False,
                half=self._use_fp16,
            )[0]

            # Build a simple appearance descriptor from the crop itself
            # (color histogram + spatial features) as a fallback embedding
            return self._compute_appearance_embedding(crop)

        except Exception as e:
            print(f"[DetectorTracker] ⚠️  ReID embedding extraction failed: {e}")
            return None

    # ------------------------------------------------------------------
    @staticmethod
    def _compute_appearance_embedding(crop: np.ndarray) -> np.ndarray:
        """
        Compute a lightweight appearance embedding from a player crop.

        Uses a combination of:
          - HSV color histogram (captures jersey color)
          - Spatial moment features (captures silhouette)

        Returns:
            Normalized feature vector (np.ndarray).
        """
        import cv2

        if crop.size == 0:
            return np.zeros(128, dtype=np.float32)

        # Resize to standard size for consistency
        resized = cv2.resize(crop, (64, 128), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

        # Color histogram — captures jersey color/texture
        h_hist = cv2.calcHist([hsv], [0], None, [32], [0, 180]).flatten()
        s_hist = cv2.calcHist([hsv], [1], None, [32], [0, 256]).flatten()
        v_hist = cv2.calcHist([hsv], [2], None, [32], [0, 256]).flatten()

        # Spatial features — upper (torso) vs lower (legs) color split
        mid = resized.shape[0] // 2
        upper_hsv = hsv[:mid]
        lower_hsv = hsv[mid:]

        upper_h = cv2.calcHist([upper_hsv], [0], None, [16], [0, 180]).flatten()
        lower_h = cv2.calcHist([lower_hsv], [0], None, [16], [0, 180]).flatten()

        # Concatenate all features
        embedding = np.concatenate([h_hist, s_hist, v_hist, upper_h, lower_h])

        # L2 normalize
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        return embedding.astype(np.float32)

    # ------------------------------------------------------------------
    def reset(self):
        """
        Clear all tracker state.

        Must be called between processing different videos to prevent
        ID leakage across clips.
        """
        # Ultralytics stores tracker state on the model's predictor
        if hasattr(self.model, "predictor") and self.model.predictor is not None:
            if hasattr(self.model.predictor, "trackers"):
                for tracker in self.model.predictor.trackers:
                    tracker.reset()
        self._frame_count = 0

    # ------------------------------------------------------------------
    @property
    def frame_count(self) -> int:
        """Number of frames processed since last reset."""
        return self._frame_count
