"""
stats.py — Per-target statistics computation.

Collects centroid positions frame-by-frame and computes time-on-screen,
pixel-space distance traveled, average speed, and jersey/confidence data.
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import supervision as sv


class StatsCollector:
    """Accumulates tracking data for a single target across frames."""

    def __init__(self, video_info: sv.VideoInfo):
        self.fps: float = video_info.fps
        self.total_frames: int = video_info.total_frames or 0
        self.frames_visible: int = 0
        self.centroids: List[Tuple[float, float]] = []
        self._jersey_observations: List[Optional[str]] = []
        self._lost_frames: List[int] = []
        self._speed_per_frame: List[float] = []
        self._frame_idx = 0

    # ------------------------------------------------------------------
    def update(self, detections: sv.Detections, target_id: int) -> None:
        """
        Record stats for *target_id* in the current frame's detections.

        If the target is not present, nothing is recorded (frame counts
        as "off-screen").
        """
        self._frame_idx += 1

        if detections.tracker_id is None or len(detections) == 0:
            self._lost_frames.append(self._frame_idx)
            return

        mask = detections.tracker_id == target_id
        if not np.any(mask):
            self._lost_frames.append(self._frame_idx)
            return

        # Target is visible
        self.frames_visible += 1

        # Compute centroid of the target's bounding box
        target_box = detections.xyxy[mask][0]  # [x1, y1, x2, y2]
        cx = (target_box[0] + target_box[2]) / 2.0
        cy = (target_box[1] + target_box[3]) / 2.0
        self.centroids.append((cx, cy))

        # Per-frame speed
        if len(self.centroids) >= 2:
            dx = self.centroids[-1][0] - self.centroids[-2][0]
            dy = self.centroids[-1][1] - self.centroids[-2][1]
            speed = math.sqrt(dx * dx + dy * dy) * self.fps
            self._speed_per_frame.append(speed)

    # ------------------------------------------------------------------
    def compute(self) -> Dict:
        """
        Return aggregated statistics.

        Returns:
            dict with tracking analytics including speed, visibility,
            distance, and timeline events.
        """
        total_duration = (
            self.total_frames / self.fps if self.fps > 0 else 0.0
        )
        time_on_screen = (
            self.frames_visible / self.fps if self.fps > 0 else 0.0
        )
        visibility_pct = (
            (self.frames_visible / self.total_frames * 100.0)
            if self.total_frames > 0
            else 0.0
        )

        # Pixel-space distance: sum of Euclidean distances between
        # consecutive centroid positions.
        distance_px = 0.0
        for i in range(1, len(self.centroids)):
            dx = self.centroids[i][0] - self.centroids[i - 1][0]
            dy = self.centroids[i][1] - self.centroids[i - 1][1]
            distance_px += math.sqrt(dx * dx + dy * dy)

        avg_speed = distance_px / time_on_screen if time_on_screen > 0 else 0.0

        # Speed analytics
        max_speed = max(self._speed_per_frame) if self._speed_per_frame else 0.0

        # Acceleration events (speed change > 50% between consecutive frames)
        accel_events = 0
        for i in range(1, len(self._speed_per_frame)):
            prev = self._speed_per_frame[i - 1]
            curr = self._speed_per_frame[i]
            if prev > 0 and abs(curr - prev) / prev > 0.5:
                accel_events += 1

        return {
            "time_on_screen_s": round(time_on_screen, 2),
            "total_duration_s": round(total_duration, 2),
            "visibility_pct": round(visibility_pct, 1),
            "distance_px": round(distance_px, 1),
            "avg_speed_px_per_s": round(avg_speed, 1),
            "max_speed_px_per_s": round(max_speed, 1),
            "acceleration_events": accel_events,
            "frames_visible": self.frames_visible,
            "total_frames": self.total_frames,
            "frames_lost": len(self._lost_frames),
        }
