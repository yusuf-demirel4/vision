"""
confidence_scorer.py — Composite per-frame tracking confidence.

Combines multiple signal sources into a single confidence score
that drives recovery logic, UI alerts, and analytics reliability.

Score components:
  - Detection confidence  (YOLO bbox confidence)
  - Tracker quality       (track age + consecutive matches)
  - OCR consistency       (jersey number matches expected?)
  - ReID similarity       (appearance embedding distance to reference)

Without this, the tracker lacks self-awareness.
With this, the tracker becomes adaptive + intelligent.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import supervision as sv

import config


@dataclass
class FrameScore:
    """Per-frame confidence breakdown."""

    frame_idx: int = 0
    detection_conf: float = 0.0     # YOLO bbox confidence [0, 1]
    tracker_quality: float = 0.0    # track consistency [0, 1]
    ocr_consistency: float = 0.0    # jersey number match [0 or 1]
    reid_similarity: float = 0.0    # cosine similarity to reference [0, 1]
    composite: float = 0.0         # weighted final score [0, 1]
    target_visible: bool = False    # whether target was found in this frame


class ConfidenceScorer:
    """
    Computes and tracks composite confidence scores per frame.

    The composite score is a weighted average of four signals.  When
    the score drops below ``config.CONFIDENCE_RECOVERY_THRESHOLD``
    for ``config.CONFIDENCE_RECOVERY_INTERVAL`` consecutive frames,
    the recovery system should trigger a ReID-based relock.
    """

    # Weight presets — tuned for basketball tracking
    WEIGHT_DETECTION = 0.30
    WEIGHT_TRACKER = 0.25
    WEIGHT_OCR = 0.15
    WEIGHT_REID = 0.30

    def __init__(self):
        self.history: List[FrameScore] = []
        self._expected_jersey: Optional[str] = None
        self._reference_embedding: Optional[np.ndarray] = None
        self._consecutive_low: int = 0

    # ------------------------------------------------------------------
    def set_reference(
        self,
        jersey_number: Optional[str] = None,
        reid_embedding: Optional[np.ndarray] = None,
    ):
        """
        Set the reference identity captured at target-lock time.

        Args:
            jersey_number: Expected jersey number string (e.g. "23").
            reid_embedding: Reference ReID appearance embedding vector.
        """
        if jersey_number is not None:
            self._expected_jersey = jersey_number
            print(f"[ConfidenceScorer] 🔢 Reference jersey: #{jersey_number}")
        if reid_embedding is not None:
            self._reference_embedding = reid_embedding
            print(f"[ConfidenceScorer] 🎯 Reference embedding captured "
                  f"(dim={len(reid_embedding)})")

    # ------------------------------------------------------------------
    def score(
        self,
        frame_idx: int,
        detections: sv.Detections,
        target_id: int,
        current_jersey: Optional[str] = None,
        current_embedding: Optional[np.ndarray] = None,
    ) -> FrameScore:
        """
        Compute composite confidence for the target in a single frame.

        Args:
            frame_idx: Current frame index.
            detections: Tracked detections for this frame.
            target_id: The tracker_id we're monitoring.
            current_jersey: OCR-detected jersey number (if available).
            current_embedding: Current ReID embedding (if available).

        Returns:
            FrameScore with all sub-scores and the composite.
        """
        fs = FrameScore(frame_idx=frame_idx)

        if detections.tracker_id is None or len(detections) == 0:
            self._consecutive_low += 1
            self.history.append(fs)
            return fs

        # Find the target in detections
        mask = detections.tracker_id == target_id
        if not np.any(mask):
            self._consecutive_low += 1
            self.history.append(fs)
            return fs

        fs.target_visible = True
        target_idx = np.where(mask)[0][0]

        # ── 1. Detection confidence ──────────────────────────────
        if detections.confidence is not None:
            fs.detection_conf = float(detections.confidence[target_idx])

        # ── 2. Tracker quality ───────────────────────────────────
        # Approximated by: how many recent frames the target was visible
        recent_window = 30
        recent = self.history[-recent_window:]
        if recent:
            visible_count = sum(1 for s in recent if s.target_visible)
            fs.tracker_quality = visible_count / len(recent)
        else:
            fs.tracker_quality = 1.0  # first frame — assume good

        # ── 3. OCR consistency ───────────────────────────────────
        if self._expected_jersey is not None and current_jersey is not None:
            fs.ocr_consistency = 1.0 if current_jersey == self._expected_jersey else 0.0
        else:
            # No OCR data — use neutral score (don't penalize)
            fs.ocr_consistency = 0.5

        # ── 4. ReID similarity ───────────────────────────────────
        if self._reference_embedding is not None and current_embedding is not None:
            fs.reid_similarity = self._cosine_similarity(
                self._reference_embedding, current_embedding
            )
        else:
            # No ReID data — use neutral score
            fs.reid_similarity = 0.5

        # ── Composite score ──────────────────────────────────────
        fs.composite = (
            self.WEIGHT_DETECTION * fs.detection_conf
            + self.WEIGHT_TRACKER * fs.tracker_quality
            + self.WEIGHT_OCR * fs.ocr_consistency
            + self.WEIGHT_REID * fs.reid_similarity
        )

        # Track consecutive low-confidence frames
        if fs.composite < config.CONFIDENCE_RECOVERY_THRESHOLD:
            self._consecutive_low += 1
        else:
            self._consecutive_low = 0

        self.history.append(fs)
        return fs

    # ------------------------------------------------------------------
    def needs_recovery(self) -> bool:
        """
        Check if the target has had low confidence long enough
        to trigger ReID-based recovery.

        Returns:
            True if recovery should be triggered.
        """
        return self._consecutive_low >= config.CONFIDENCE_RECOVERY_INTERVAL

    # ------------------------------------------------------------------
    def get_confidence_timeline(self) -> Dict:
        """
        Return the full confidence history for timeline display.

        Returns:
            Dict with lists of per-frame scores for plotting.
        """
        return {
            "frame_indices": [s.frame_idx for s in self.history],
            "composite": [s.composite for s in self.history],
            "detection_conf": [s.detection_conf for s in self.history],
            "tracker_quality": [s.tracker_quality for s in self.history],
            "ocr_consistency": [s.ocr_consistency for s in self.history],
            "reid_similarity": [s.reid_similarity for s in self.history],
            "target_visible": [s.target_visible for s in self.history],
        }

    # ------------------------------------------------------------------
    def get_summary(self) -> Dict:
        """
        Return aggregate confidence statistics.

        Returns:
            Dict with mean/min scores, lost-frame counts, etc.
        """
        if not self.history:
            return {"error": "No frames scored yet"}

        composites = [s.composite for s in self.history]
        visible = [s for s in self.history if s.target_visible]

        return {
            "mean_confidence": round(np.mean(composites), 3) if composites else 0.0,
            "min_confidence": round(np.min(composites), 3) if composites else 0.0,
            "max_confidence": round(np.max(composites), 3) if composites else 0.0,
            "frames_scored": len(self.history),
            "frames_target_visible": len(visible),
            "frames_target_lost": len(self.history) - len(visible),
            "recovery_triggers": self._count_recovery_events(),
            "avg_detection_conf": round(
                np.mean([s.detection_conf for s in visible]), 3
            ) if visible else 0.0,
            "avg_reid_similarity": round(
                np.mean([s.reid_similarity for s in visible]), 3
            ) if visible else 0.0,
        }

    # ------------------------------------------------------------------
    def _count_recovery_events(self) -> int:
        """Count how many times consecutive-low crossed the threshold."""
        events = 0
        consecutive = 0
        threshold = config.CONFIDENCE_RECOVERY_INTERVAL
        for s in self.history:
            if s.composite < config.CONFIDENCE_RECOVERY_THRESHOLD:
                consecutive += 1
                if consecutive == threshold:
                    events += 1
            else:
                consecutive = 0
        return events

    # ------------------------------------------------------------------
    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors, clamped to [0, 1]."""
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        sim = float(np.dot(a, b) / (norm_a * norm_b))
        return max(0.0, min(1.0, sim))

    # ------------------------------------------------------------------
    def reset(self):
        """Clear all scoring state."""
        self.history.clear()
        self._expected_jersey = None
        self._reference_embedding = None
        self._consecutive_low = 0
