"""
pose_estimator.py — YOLOv8 pose estimation wrapper.

Provides a lazy-loaded YOLO-Pose model, structured ``PoseResult`` output,
target matching via IoU, and helper utilities for biomechanical analysis
(arm angle, stance classification, body orientation).

COCO keypoint indices:
  0=nose  1=left_eye  2=right_eye  3=left_ear  4=right_ear
  5=left_shoulder  6=right_shoulder  7=left_elbow  8=right_elbow
  9=left_wrist  10=right_wrist  11=left_hip  12=right_hip
  13=left_knee  14=right_knee  15=left_ankle  16=right_ankle
"""

import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

import config
from core.target_locker import _compute_iou


# ── Structured result ──────────────────────────────────────────────────
@dataclass
class PoseResult:
    """Container returned by :meth:`PoseEstimator.estimate`.

    Attributes:
        keypoints:   (N, 17, 3) array — x, y, confidence per person.
        boxes:       (N, 4) array — xyxy bounding boxes.
        num_persons: Number of detected persons.
    """

    keypoints: np.ndarray
    boxes: np.ndarray
    num_persons: int


# ── Estimator ──────────────────────────────────────────────────────────
class PoseEstimator:
    """
    Wraps a YOLOv8-Pose model with lazy loading and convenience helpers.
    """

    def __init__(self):
        self._model = None

    # ------------------------------------------------------------------
    # Lazy loading — YOLO model is heavy, only load on first use
    # ------------------------------------------------------------------
    def _load_model(self):
        """Load the YOLO-Pose model if not already loaded."""
        if self._model is not None:
            return
        from ultralytics import YOLO

        print(f"🦴 [PoseEstimator] Loading {config.POSE_MODEL} on {config.DEVICE} ...")
        self._model = YOLO(config.POSE_MODEL)
        print("🦴 [PoseEstimator] Model loaded.")

    # ------------------------------------------------------------------
    def estimate(self, frame: np.ndarray) -> PoseResult:
        """
        Run pose estimation on a full frame.

        Args:
            frame: BGR numpy array (H, W, 3).

        Returns:
            A :class:`PoseResult` with keypoints, boxes, and person count.
        """
        self._load_model()

        results = self._model(
            frame,
            conf=config.POSE_CONF_THRESHOLD,
            device=config.DEVICE,
            verbose=False,
        )

        result = results[0]

        # Extract keypoints and boxes from the YOLO result
        if result.keypoints is not None and len(result.keypoints):
            kpts = result.keypoints.data.cpu().numpy()     # (N, 17, 3)
            boxes = result.boxes.xyxy.cpu().numpy()         # (N, 4)
        else:
            kpts = np.empty((0, 17, 3), dtype=np.float32)
            boxes = np.empty((0, 4), dtype=np.float32)

        return PoseResult(
            keypoints=kpts,
            boxes=boxes,
            num_persons=int(kpts.shape[0]),
        )

    # ------------------------------------------------------------------
    def get_target_pose(
        self, pose_result: PoseResult, target_bbox: np.ndarray
    ) -> Optional[np.ndarray]:
        """
        Match a pose to a target bounding box via IoU.

        Args:
            pose_result:  Output of :meth:`estimate`.
            target_bbox:  [x1, y1, x2, y2] bounding box of the target.

        Returns:
            (17, 3) keypoints array for the best-matching person,
            or ``None`` if no match exceeds a minimal IoU threshold.
        """
        if pose_result.num_persons == 0:
            return None

        target_list = target_bbox.tolist()

        best_iou = 0.0
        best_idx: Optional[int] = None

        for i in range(pose_result.num_persons):
            iou = _compute_iou(target_list, pose_result.boxes[i].tolist())
            if iou > best_iou:
                best_iou = iou
                best_idx = i

        if best_idx is None or best_iou < 0.2:
            return None

        print(
            f"🦴 [PoseEstimator] Matched pose #{best_idx} to target "
            f"(IoU={best_iou:.3f})"
        )
        return pose_result.keypoints[best_idx]

    # ------------------------------------------------------------------
    # Helper utilities
    # ------------------------------------------------------------------
    @staticmethod
    def compute_arm_angle(keypoints_17x3: np.ndarray) -> Optional[float]:
        """
        Compute the angle at the right elbow (shoulder → elbow → wrist).

        Uses COCO indices: 6 = right_shoulder, 8 = right_elbow,
        10 = right_wrist.

        Args:
            keypoints_17x3: (17, 3) array with x, y, confidence.

        Returns:
            Angle in degrees (0–180), or ``None`` if any keypoint has
            confidence below 0.3.
        """
        shoulder = keypoints_17x3[6]
        elbow = keypoints_17x3[8]
        wrist = keypoints_17x3[10]

        # Confidence gate
        min_conf = 0.3
        if shoulder[2] < min_conf or elbow[2] < min_conf or wrist[2] < min_conf:
            return None

        # Vectors from elbow to shoulder and elbow to wrist
        v1 = np.array([shoulder[0] - elbow[0], shoulder[1] - elbow[1]])
        v2 = np.array([wrist[0] - elbow[0], wrist[1] - elbow[1]])

        cos_angle = np.dot(v1, v2) / (
            np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8
        )
        cos_angle = float(np.clip(cos_angle, -1.0, 1.0))
        return math.degrees(math.acos(cos_angle))

    # ------------------------------------------------------------------
    @staticmethod
    def detect_stance(keypoints_17x3: np.ndarray) -> str:
        """
        Classify stance based on knee angles and hip-ankle distance.

        Returns one of: ``'standing'``, ``'running'``, ``'jumping'``,
        ``'crouching'``.
        """
        min_conf = 0.3

        # Key points
        l_hip, r_hip = keypoints_17x3[11], keypoints_17x3[12]
        l_knee, r_knee = keypoints_17x3[13], keypoints_17x3[14]
        l_ankle, r_ankle = keypoints_17x3[15], keypoints_17x3[16]

        # Check if we have sufficient confidence
        hip_pts = [l_hip, r_hip]
        knee_pts = [l_knee, r_knee]
        ankle_pts = [l_ankle, r_ankle]
        if any(p[2] < min_conf for p in hip_pts + knee_pts + ankle_pts):
            return "standing"  # default when uncertain

        # Average hip and ankle y-positions
        avg_hip_y = (l_hip[1] + r_hip[1]) / 2.0
        avg_ankle_y = (l_ankle[1] + r_ankle[1]) / 2.0
        hip_ankle_dist = abs(avg_ankle_y - avg_hip_y)

        # Knee angle helper (hip → knee → ankle)
        def _knee_angle(hip, knee, ankle):
            v1 = np.array([hip[0] - knee[0], hip[1] - knee[1]])
            v2 = np.array([ankle[0] - knee[0], ankle[1] - knee[1]])
            cos_a = np.dot(v1, v2) / (
                np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8
            )
            cos_a = float(np.clip(cos_a, -1.0, 1.0))
            return math.degrees(math.acos(cos_a))

        l_angle = _knee_angle(l_hip, l_knee, l_ankle)
        r_angle = _knee_angle(r_hip, r_knee, r_ankle)
        avg_knee_angle = (l_angle + r_angle) / 2.0

        # --- Jumping: ankles are *above* or very close to hip level ----
        # In image coords, lower y = higher position
        if avg_ankle_y < avg_hip_y + hip_ankle_dist * 0.3:
            return "jumping"

        # --- Crouching: deep knee bend ---------------------------------
        if avg_knee_angle < 100.0:
            return "crouching"

        # --- Running: asymmetric knee angles ---------------------------
        if abs(l_angle - r_angle) > 30.0:
            return "running"

        return "standing"

    # ------------------------------------------------------------------
    @staticmethod
    def estimate_orientation(
        keypoints_17x3: np.ndarray,
    ) -> Optional[float]:
        """
        Estimate body orientation from the shoulder line.

        Uses COCO indices: 5 = left_shoulder, 6 = right_shoulder.

        Args:
            keypoints_17x3: (17, 3) keypoint array.

        Returns:
            Angle in degrees (0 = facing right, 90 = facing camera),
            or ``None`` if shoulder keypoints lack confidence.
        """
        l_shoulder = keypoints_17x3[5]
        r_shoulder = keypoints_17x3[6]

        min_conf = 0.3
        if l_shoulder[2] < min_conf or r_shoulder[2] < min_conf:
            return None

        dx = r_shoulder[0] - l_shoulder[0]
        dy = r_shoulder[1] - l_shoulder[1]
        angle = math.degrees(math.atan2(dy, dx))
        return angle
