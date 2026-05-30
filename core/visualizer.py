"""
visualizer.py — Supervision-based frame annotation.

Draws bounding boxes, traces, heatmaps, jersey numbers, confidence
indicators, and pose skeletons for a single tracked target.
All annotators are stateful and persist across the video processing loop.
"""

import cv2
import numpy as np
import supervision as sv

import config

# Compat: supervision renamed BoundingBoxAnnotator → BoxAnnotator in ~0.26+
_BoxAnnotator = getattr(sv, "BoundingBoxAnnotator", sv.BoxAnnotator)


# ── COCO skeleton connections for pose drawing ────────────────────────────
_SKELETON_CONNECTIONS = [
    (0, 1), (0, 2), (1, 3), (2, 4),        # head
    (5, 6),                                  # shoulders
    (5, 7), (7, 9),                          # left arm
    (6, 8), (8, 10),                         # right arm
    (5, 11), (6, 12),                        # torso
    (11, 12),                                # hips
    (11, 13), (13, 15),                      # left leg
    (12, 14), (14, 16),                      # right leg
]

_JOINT_COLORS = {
    "head": (0, 255, 255),    # cyan
    "arm": (0, 255, 136),     # green
    "torso": (255, 255, 0),   # yellow
    "leg": (255, 136, 0),     # orange
}


class Visualizer:
    """
    Holds stateful Supervision annotators and applies them per frame
    to a single target (filtered by tracker_id).

    Now supports: jersey labels, confidence indicators, pose skeleton.
    """

    def __init__(self):
        self._init_annotators()

    # ------------------------------------------------------------------
    def _init_annotators(self):
        """Create / reset all annotators."""
        self.box_annotator = _BoxAnnotator(
            thickness=config.BBOX_THICKNESS,
            color=sv.Color.from_hex("#00FF88"),  # bright green
            color_lookup=sv.ColorLookup.INDEX,
        )
        self.label_annotator = sv.LabelAnnotator(
            color=sv.Color.from_hex("#00FF88"),
            text_color=sv.Color.BLACK,
            text_scale=0.6,
            text_thickness=1,
            color_lookup=sv.ColorLookup.INDEX,
        )
        self.trace_annotator = sv.TraceAnnotator(
            color=sv.Color.from_hex("#FFD700"),  # gold trace
            position=sv.Position.CENTER,
            trace_length=config.TRACE_LENGTH,
            thickness=2,
            color_lookup=sv.ColorLookup.INDEX,
        )
        self.heatmap_annotator = sv.HeatMapAnnotator(
            position=sv.Position.BOTTOM_CENTER,
            opacity=config.HEATMAP_OPACITY,
            radius=config.HEATMAP_RADIUS,
            kernel_size=config.HEATMAP_KERNEL_SIZE,
        )

    # ------------------------------------------------------------------
    def annotate(
        self,
        frame: np.ndarray,
        detections: sv.Detections,
        target_id: int,
        jersey_number: str = None,
        confidence_score: float = None,
        target_keypoints: np.ndarray = None,
    ) -> np.ndarray:
        """
        Draw visualizations for *target_id* on a copy of *frame*.

        Applies in order: heatmap → trace → bounding box → label
        → confidence bar → jersey number → pose skeleton.

        Non-target detections are drawn with a thin, faded box so the
        user can see context.

        Args:
            frame: BGR numpy array.
            detections: Full tracked detections for this frame.
            target_id: The tracker_id to highlight.
            jersey_number: Detected jersey number string (optional).
            confidence_score: Composite confidence [0, 1] (optional).
            target_keypoints: Pose keypoints (17, 3) for target (optional).

        Returns:
            Annotated BGR frame.
        """
        scene = frame.copy()

        if detections.tracker_id is None or len(detections) == 0:
            return scene

        # --- Split into target vs. others ----------------------------------
        target_mask = detections.tracker_id == target_id
        other_mask = ~target_mask

        target_dets = detections[target_mask]
        other_dets = detections[other_mask]

        # --- Draw context boxes for non-target detections ------------------
        if len(other_dets) > 0:
            ctx_box = _BoxAnnotator(
                thickness=1,
                color=sv.Color.from_hex("#666666"),
                color_lookup=sv.ColorLookup.INDEX,
            )
            scene = ctx_box.annotate(scene=scene, detections=other_dets)

        # --- Heatmap (must receive ONLY target for meaningful accumulation) -
        if len(target_dets) > 0:
            scene = self.heatmap_annotator.annotate(
                scene=scene, detections=target_dets
            )

        # --- Trace (movement path) -----------------------------------------
        if len(target_dets) > 0:
            scene = self.trace_annotator.annotate(
                scene=scene, detections=target_dets
            )

        # --- Bounding box + label for target --------------------------------
        if len(target_dets) > 0:
            scene = self.box_annotator.annotate(
                scene=scene, detections=target_dets
            )

            # Build label text
            label_parts = [f"TARGET #{target_id}"]
            if jersey_number:
                label_parts.append(f"Jersey: #{jersey_number}")
            labels = [" | ".join(label_parts)]

            scene = self.label_annotator.annotate(
                scene=scene, detections=target_dets, labels=labels
            )

        # --- Confidence bar overlay ----------------------------------------
        if len(target_dets) > 0 and confidence_score is not None:
            scene = self._draw_confidence_bar(
                scene, target_dets.xyxy[0], confidence_score
            )

        # --- Pose skeleton overlay -----------------------------------------
        if len(target_dets) > 0 and target_keypoints is not None:
            scene = self._draw_skeleton(scene, target_keypoints)

        return scene

    # ------------------------------------------------------------------
    @staticmethod
    def _draw_confidence_bar(
        scene: np.ndarray,
        bbox: np.ndarray,
        score: float,
    ) -> np.ndarray:
        """
        Draw a small confidence bar below the target's bounding box.

        Color transitions: red (0.0) → yellow (0.5) → green (1.0).
        """
        x1, y1, x2, y2 = map(int, bbox)
        bar_y = y2 + 4
        bar_h = 6
        bar_w = x2 - x1

        if bar_y + bar_h >= scene.shape[0]:
            return scene

        # Background (dark)
        cv2.rectangle(
            scene,
            (x1, bar_y),
            (x2, bar_y + bar_h),
            (30, 30, 30),
            -1,
        )

        # Filled portion
        fill_w = int(bar_w * max(0.0, min(1.0, score)))
        if fill_w > 0:
            # Color: red → yellow → green based on score
            if score < 0.5:
                r = 255
                g = int(255 * (score / 0.5))
            else:
                r = int(255 * (1.0 - (score - 0.5) / 0.5))
                g = 255
            color = (0, g, r)  # BGR

            cv2.rectangle(
                scene,
                (x1, bar_y),
                (x1 + fill_w, bar_y + bar_h),
                color,
                -1,
            )

        # Border
        cv2.rectangle(
            scene,
            (x1, bar_y),
            (x2, bar_y + bar_h),
            (80, 80, 80),
            1,
        )

        return scene

    # ------------------------------------------------------------------
    @staticmethod
    def _draw_skeleton(
        scene: np.ndarray,
        keypoints: np.ndarray,
    ) -> np.ndarray:
        """
        Draw COCO pose skeleton on the scene.

        Args:
            scene: BGR frame.
            keypoints: (17, 3) array — x, y, confidence per joint.

        Returns:
            Scene with skeleton drawn.
        """
        if keypoints is None or keypoints.shape[0] < 17:
            return scene

        min_conf = 0.3  # only draw joints above this confidence

        # Draw limb connections
        for i, j in _SKELETON_CONNECTIONS:
            if keypoints[i, 2] < min_conf or keypoints[j, 2] < min_conf:
                continue

            pt1 = (int(keypoints[i, 0]), int(keypoints[i, 1]))
            pt2 = (int(keypoints[j, 0]), int(keypoints[j, 1]))

            # Determine color by body region
            if i <= 4 or j <= 4:
                color = _JOINT_COLORS["head"]
            elif i in (5, 6, 7, 8, 9, 10) and j in (5, 6, 7, 8, 9, 10):
                color = _JOINT_COLORS["arm"]
            elif (i in (5, 6, 11, 12) and j in (5, 6, 11, 12)):
                color = _JOINT_COLORS["torso"]
            else:
                color = _JOINT_COLORS["leg"]

            cv2.line(scene, pt1, pt2, color, 2, cv2.LINE_AA)

        # Draw joints
        for k in range(17):
            if keypoints[k, 2] < min_conf:
                continue
            pt = (int(keypoints[k, 0]), int(keypoints[k, 1]))
            cv2.circle(scene, pt, 3, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(scene, pt, 3, (0, 0, 0), 1, cv2.LINE_AA)

        return scene

    # ------------------------------------------------------------------
    def render_heatmap_standalone(
        self,
        frame: np.ndarray,
        detections_history: list,
        target_id: int,
    ) -> np.ndarray:
        """
        Render a clean heatmap (no boxes/traces) for export.

        Args:
            frame: Background frame (BGR).
            detections_history: List of sv.Detections across all frames.
            target_id: Target tracker_id.

        Returns:
            BGR frame with heatmap overlay only.
        """
        clean_heatmap = sv.HeatMapAnnotator(
            position=sv.Position.BOTTOM_CENTER,
            opacity=0.5,
            radius=config.HEATMAP_RADIUS,
            kernel_size=config.HEATMAP_KERNEL_SIZE,
        )

        scene = frame.copy()
        for dets in detections_history:
            if dets.tracker_id is None:
                continue
            mask = dets.tracker_id == target_id
            target_dets = dets[mask]
            if len(target_dets) > 0:
                scene = clean_heatmap.annotate(scene=scene, detections=target_dets)

        return scene

    # ------------------------------------------------------------------
    def reset(self):
        """Recreate annotators (clears heatmap accumulation state)."""
        self._init_annotators()
