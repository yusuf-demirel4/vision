"""
pose_stats.py — Pose-based statistics accumulator.

Follows the same accumulation-then-compute pattern as :mod:`core.stats`.
Records per-frame stance classification, ankle-based speed, arm angles,
and fires event counters for acceleration bursts and shooting-form frames.
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import supervision as sv

from core.pose_estimator import PoseEstimator


class PoseStatsCollector:
    """
    Accumulates pose keypoint data frame-by-frame and computes
    aggregate biomechanical statistics.
    """

    # Speed-delta threshold (px/s²) to count as an acceleration event
    _ACCEL_THRESHOLD: float = 150.0

    # Arm-angle range (degrees) that suggests a shooting motion
    _SHOT_ANGLE_MIN: float = 140.0
    _SHOT_ANGLE_MAX: float = 180.0

    def __init__(self, video_info: sv.VideoInfo):
        """
        Initialise accumulators.

        Args:
            video_info: Supervision VideoInfo used to derive fps and
                        frame timing.
        """
        self.fps: float = video_info.fps if video_info.fps > 0 else 30.0

        # Per-frame records
        self._stances: List[str] = []
        self._speeds: List[float] = []        # px / s
        self._arm_angles: List[float] = []

        # Previous ankle position for speed computation
        self._prev_ankle: Optional[Tuple[float, float]] = None
        self._prev_speed: Optional[float] = None

        # Event counters
        self._acceleration_events: int = 0
        self._shooting_form_events: int = 0
        self._frames_with_pose: int = 0

        # Reuse a shared estimator instance for stance / arm helpers
        self._estimator = PoseEstimator()

    # ------------------------------------------------------------------
    def update(
        self, keypoints: Optional[np.ndarray], frame_idx: int
    ) -> None:
        """
        Ingest keypoints for a single frame.

        Args:
            keypoints: (17, 3) array from :class:`PoseEstimator`, or
                       ``None`` when the target is not visible.
            frame_idx: Zero-based frame counter (unused for now but
                       available for future per-frame logging).
        """
        if keypoints is None:
            self._prev_ankle = None
            self._prev_speed = None
            return

        self._frames_with_pose += 1

        # --- Stance classification -------------------------------------
        stance = self._estimator.detect_stance(keypoints)
        self._stances.append(stance)

        # --- Ankle-based speed -----------------------------------------
        l_ankle = keypoints[15]
        r_ankle = keypoints[16]

        min_conf = 0.3
        if l_ankle[2] >= min_conf and r_ankle[2] >= min_conf:
            ankle_x = (l_ankle[0] + r_ankle[0]) / 2.0
            ankle_y = (l_ankle[1] + r_ankle[1]) / 2.0

            if self._prev_ankle is not None:
                dx = ankle_x - self._prev_ankle[0]
                dy = ankle_y - self._prev_ankle[1]
                dist_px = math.sqrt(dx * dx + dy * dy)
                speed = dist_px * self.fps  # px / s
                self._speeds.append(speed)

                # Acceleration event check
                if self._prev_speed is not None:
                    accel = abs(speed - self._prev_speed) * self.fps
                    if accel > self._ACCEL_THRESHOLD:
                        self._acceleration_events += 1

                self._prev_speed = speed

            self._prev_ankle = (ankle_x, ankle_y)
        else:
            # Insufficient confidence — reset continuity
            self._prev_ankle = None
            self._prev_speed = None

        # --- Arm angle / shooting form ---------------------------------
        arm_angle = self._estimator.compute_arm_angle(keypoints)
        if arm_angle is not None:
            self._arm_angles.append(arm_angle)
            if self._SHOT_ANGLE_MIN <= arm_angle <= self._SHOT_ANGLE_MAX:
                self._shooting_form_events += 1

    # ------------------------------------------------------------------
    def compute(self) -> Dict:
        """
        Return aggregated pose statistics.

        Returns:
            dict with keys:
                - ``max_speed_px_per_s``
                - ``avg_speed_px_per_s``
                - ``stance_distribution``   (dict[str, float] — percentages)
                - ``acceleration_events``
                - ``shooting_form_events``
                - ``frames_with_pose``
        """
        # Speeds
        max_speed = float(max(self._speeds)) if self._speeds else 0.0
        avg_speed = (
            float(np.mean(self._speeds)) if self._speeds else 0.0
        )

        # Stance distribution — percentage of pose-frames in each class
        stance_dist: Dict[str, float] = {}
        total_stances = len(self._stances)
        if total_stances > 0:
            for stance in set(self._stances):
                count = self._stances.count(stance)
                stance_dist[stance] = round(count / total_stances * 100.0, 1)

        return {
            "max_speed_px_per_s": round(max_speed, 1),
            "avg_speed_px_per_s": round(avg_speed, 1),
            "stance_distribution": stance_dist,
            "acceleration_events": self._acceleration_events,
            "shooting_form_events": self._shooting_form_events,
            "frames_with_pose": self._frames_with_pose,
        }
