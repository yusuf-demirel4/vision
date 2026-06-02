"""
confidence_scorer.py — Composite per-frame tracking confidence engine.

Produces a single 0.0→1.0 confidence score every frame by combining
five independent signals, applying EMA smoothing, and evaluating
against a tiered threshold system.

Signals:
  1. Detection confidence   — YOLO bbox score
  2. ReID similarity        — cosine distance to reference embedding
  3. Bbox stability         — IoU + size consistency vs previous frame
  4. Track age              — consecutive-visible streak length
  5. OCR consistency        — jersey number matches expected?

Threshold tiers:
  ● STABLE   ≥ 0.60   normal tracking
  ● WARNING  ≥ 0.40   caution — may be drifting
  ● CRITICAL ≥ 0.20   likely wrong target or partially lost
  ● LOST     < 0.20   target not visible or fully lost

Recovery trigger:
  N consecutive frames below CONFIDENCE_RECOVERY_THRESHOLD → ReID relock.

Without this, the tracker lacks self-awareness.
With this, the tracker becomes adaptive + intelligent.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

import numpy as np
import supervision as sv

import config


# ── Confidence level tiers ────────────────────────────────────────────────
class ConfidenceLevel(str, Enum):
    """Tiered confidence classification for UI and decision logic."""

    STABLE = "STABLE"       # ≥ 0.60 — tracking is reliable
    WARNING = "WARNING"     # ≥ 0.40 — caution
    CRITICAL = "CRITICAL"   # ≥ 0.20 — likely drifting
    LOST = "LOST"           # <  0.20 — target not found


# Tier thresholds (can be overridden in config.py)
_TIER_STABLE = getattr(config, "CONFIDENCE_TIER_STABLE", 0.60)
_TIER_WARNING = getattr(config, "CONFIDENCE_TIER_WARNING", 0.40)
_TIER_CRITICAL = getattr(config, "CONFIDENCE_TIER_CRITICAL", 0.20)


def _classify_level(score: float) -> ConfidenceLevel:
    """Map a 0→1 score to a tier."""
    if score >= _TIER_STABLE:
        return ConfidenceLevel.STABLE
    if score >= _TIER_WARNING:
        return ConfidenceLevel.WARNING
    if score >= _TIER_CRITICAL:
        return ConfidenceLevel.CRITICAL
    return ConfidenceLevel.LOST


# ── Per-frame score dataclass ─────────────────────────────────────────────
@dataclass
class FrameScore:
    """Per-frame confidence breakdown."""

    frame_idx: int = 0

    # ── Raw sub-signals (all 0→1) ──
    detection_conf: float = 0.0       # YOLO bbox confidence
    reid_similarity: float = 0.0      # cosine similarity to reference
    bbox_stability: float = 0.0       # IoU + size consistency vs prev frame
    track_age: float = 0.0            # normalized consecutive-visible streak
    ocr_consistency: float = 0.0      # jersey number match

    # ── Aggregated ──
    composite_raw: float = 0.0        # weighted average (before smoothing)
    composite: float = 0.0            # EMA-smoothed final score
    level: ConfidenceLevel = ConfidenceLevel.LOST
    target_visible: bool = False


# ── Main scorer ───────────────────────────────────────────────────────────
class ConfidenceScorer:
    """
    Computes, smooths, and tracks composite confidence scores per frame.

    The composite score is a weighted average of five signals, passed
    through an EMA smoother.  When the *smoothed* score drops below
    ``config.CONFIDENCE_RECOVERY_THRESHOLD`` for
    ``config.CONFIDENCE_RECOVERY_INTERVAL`` consecutive frames,
    ``needs_recovery()`` returns True and the pipeline should trigger
    a ReID-based relock.
    """

    # ── Weight presets (tuned for basketball) ─────────────────────────
    WEIGHT_DETECTION = 0.25
    WEIGHT_REID = 0.25
    WEIGHT_BBOX_STABILITY = 0.20
    WEIGHT_TRACK_AGE = 0.15
    WEIGHT_OCR = 0.15

    # ── Track-age normalizer: streak length that maps to 1.0 ──────────
    _TRACK_AGE_SATURATE = 30  # 30 consecutive visible → 1.0

    # ── EMA smoothing factor (higher = more responsive, lower = stabler)
    _EMA_ALPHA = getattr(config, "CONFIDENCE_EMA_ALPHA", 0.30)

    def __init__(self):
        self.history: List[FrameScore] = []

        # Reference identity
        self._expected_jersey: Optional[str] = None
        self._reference_embedding: Optional[np.ndarray] = None

        # Internal state
        self._consecutive_low: int = 0
        self._consecutive_visible: int = 0
        self._prev_bbox: Optional[np.ndarray] = None  # [x1,y1,x2,y2]
        self._smoothed_composite: Optional[float] = None

    # ------------------------------------------------------------------
    #  Reference management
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
            print(
                f"[ConfidenceScorer] 🎯 Reference embedding captured "
                f"(dim={len(reid_embedding)})"
            )

    # ------------------------------------------------------------------
    #  Core scoring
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
            FrameScore with all sub-scores and the smoothed composite.
        """
        fs = FrameScore(frame_idx=frame_idx)

        # ── Target not present at all ────────────────────────────
        if detections.tracker_id is None or len(detections) == 0:
            self._on_target_lost(fs)
            return fs

        mask = detections.tracker_id == target_id
        if not np.any(mask):
            self._on_target_lost(fs)
            return fs

        # ── Target found ─────────────────────────────────────────
        fs.target_visible = True
        self._consecutive_visible += 1
        target_idx = np.where(mask)[0][0]
        current_bbox = detections.xyxy[target_idx]

        # ── 1. Detection confidence ──────────────────────────────
        if detections.confidence is not None:
            fs.detection_conf = float(
                np.clip(detections.confidence[target_idx], 0.0, 1.0)
            )

        # ── 2. ReID similarity ───────────────────────────────────
        if self._reference_embedding is not None and current_embedding is not None:
            fs.reid_similarity = self._cosine_similarity(
                self._reference_embedding, current_embedding
            )
        else:
            fs.reid_similarity = 0.5  # neutral when no data

        # ── 3. Bbox stability ────────────────────────────────────
        fs.bbox_stability = self._compute_bbox_stability(current_bbox)
        self._prev_bbox = current_bbox.copy()

        # ── 4. Track age (consecutive-visible streak) ────────────
        fs.track_age = min(
            self._consecutive_visible / self._TRACK_AGE_SATURATE, 1.0
        )

        # ── 5. OCR consistency ───────────────────────────────────
        if self._expected_jersey is not None and current_jersey is not None:
            fs.ocr_consistency = (
                1.0 if current_jersey == self._expected_jersey else 0.0
            )
        else:
            fs.ocr_consistency = 0.5  # neutral when no data

        # ── Weighted composite (raw) ─────────────────────────────
        fs.composite_raw = (
            self.WEIGHT_DETECTION * fs.detection_conf
            + self.WEIGHT_REID * fs.reid_similarity
            + self.WEIGHT_BBOX_STABILITY * fs.bbox_stability
            + self.WEIGHT_TRACK_AGE * fs.track_age
            + self.WEIGHT_OCR * fs.ocr_consistency
        )

        # ── EMA smoothing ────────────────────────────────────────
        if self._smoothed_composite is None:
            self._smoothed_composite = fs.composite_raw
        else:
            self._smoothed_composite = (
                self._EMA_ALPHA * fs.composite_raw
                + (1.0 - self._EMA_ALPHA) * self._smoothed_composite
            )

        fs.composite = float(np.clip(self._smoothed_composite, 0.0, 1.0))

        # ── Tier classification ──────────────────────────────────
        fs.level = _classify_level(fs.composite)

        # ── Consecutive-low counter ──────────────────────────────
        if fs.composite < config.CONFIDENCE_RECOVERY_THRESHOLD:
            self._consecutive_low += 1
        else:
            self._consecutive_low = 0

        self.history.append(fs)
        return fs

    # ------------------------------------------------------------------
    #  Bbox stability sub-scorer
    # ------------------------------------------------------------------
    def _compute_bbox_stability(self, current_bbox: np.ndarray) -> float:
        """
        Score how geometrically consistent the current bbox is with
        the previous frame's bbox.

        Combines:
          - IoU between consecutive bboxes (spatial overlap)
          - Size ratio (area consistency)

        Returns:
            0.0 → 1.0 stability score.
        """
        if self._prev_bbox is None:
            return 1.0  # first frame — assume perfect

        iou = self._iou(self._prev_bbox, current_bbox)

        # Size ratio: penalise sudden area jumps
        area_prev = max(
            (self._prev_bbox[2] - self._prev_bbox[0])
            * (self._prev_bbox[3] - self._prev_bbox[1]),
            1.0,
        )
        area_curr = max(
            (current_bbox[2] - current_bbox[0])
            * (current_bbox[3] - current_bbox[1]),
            1.0,
        )
        size_ratio = min(area_prev, area_curr) / max(area_prev, area_curr)

        # Blend: 60% IoU, 40% size consistency
        stability = 0.6 * iou + 0.4 * size_ratio
        return float(np.clip(stability, 0.0, 1.0))

    # ------------------------------------------------------------------
    #  Target-lost handler
    # ------------------------------------------------------------------
    def _on_target_lost(self, fs: FrameScore):
        """Handle a frame where the target is not found."""
        self._consecutive_visible = 0
        self._consecutive_low += 1
        self._prev_bbox = None

        # Decay smoothed composite toward 0
        if self._smoothed_composite is not None:
            self._smoothed_composite *= (1.0 - self._EMA_ALPHA)
            fs.composite = float(np.clip(self._smoothed_composite, 0.0, 1.0))
        else:
            fs.composite = 0.0

        fs.composite_raw = 0.0
        fs.level = ConfidenceLevel.LOST
        self.history.append(fs)

    # ------------------------------------------------------------------
    #  Recovery trigger
    # ------------------------------------------------------------------
    def needs_recovery(self) -> bool:
        """
        Check if the target has had low confidence long enough
        to trigger ReID-based recovery.

        Returns:
            True if recovery should be triggered.
        """
        return self._consecutive_low >= config.CONFIDENCE_RECOVERY_INTERVAL

    def reset_recovery_counter(self):
        """Reset the consecutive-low counter after a successful recovery."""
        self._consecutive_low = 0

    # ------------------------------------------------------------------
    #  Timeline (for plotting)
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
            "composite_raw": [s.composite_raw for s in self.history],
            "detection_conf": [s.detection_conf for s in self.history],
            "reid_similarity": [s.reid_similarity for s in self.history],
            "bbox_stability": [s.bbox_stability for s in self.history],
            "track_age": [s.track_age for s in self.history],
            "ocr_consistency": [s.ocr_consistency for s in self.history],
            "target_visible": [s.target_visible for s in self.history],
            "levels": [s.level.value for s in self.history],
        }

    # ------------------------------------------------------------------
    #  Summary (for stats JSON)
    # ------------------------------------------------------------------
    def get_summary(self) -> Dict:
        """
        Return aggregate confidence statistics.

        Returns:
            Dict with mean/min scores, stability metrics, tier
            distribution, lost-frame counts, and recovery events.
        """
        if not self.history:
            return {"error": "No frames scored yet"}

        composites = [s.composite for s in self.history]
        visible = [s for s in self.history if s.target_visible]

        # Tier distribution
        tier_counts = {
            ConfidenceLevel.STABLE.value: 0,
            ConfidenceLevel.WARNING.value: 0,
            ConfidenceLevel.CRITICAL.value: 0,
            ConfidenceLevel.LOST.value: 0,
        }
        for s in self.history:
            tier_counts[s.level.value] += 1

        n = len(self.history)

        return {
            # ── Aggregate scores ──
            "mean_confidence": round(float(np.mean(composites)), 3),
            "min_confidence": round(float(np.min(composites)), 3),
            "max_confidence": round(float(np.max(composites)), 3),
            "std_confidence": round(float(np.std(composites)), 3),
            # ── Frame counts ──
            "frames_scored": n,
            "frames_target_visible": len(visible),
            "frames_target_lost": n - len(visible),
            # ── Tier distribution ──
            "tier_distribution": tier_counts,
            "pct_stable": round(
                tier_counts[ConfidenceLevel.STABLE.value] / n * 100, 1
            ),
            "pct_warning_or_worse": round(
                (n - tier_counts[ConfidenceLevel.STABLE.value]) / n * 100, 1
            ),
            # ── Recovery events ──
            "recovery_triggers": self._count_recovery_events(),
            # ── Per-signal averages (visible frames only) ──
            "avg_detection_conf": round(
                float(np.mean([s.detection_conf for s in visible])), 3
            ) if visible else 0.0,
            "avg_reid_similarity": round(
                float(np.mean([s.reid_similarity for s in visible])), 3
            ) if visible else 0.0,
            "avg_bbox_stability": round(
                float(np.mean([s.bbox_stability for s in visible])), 3
            ) if visible else 0.0,
            "avg_track_age": round(
                float(np.mean([s.track_age for s in visible])), 3
            ) if visible else 0.0,
        }

    # ------------------------------------------------------------------
    #  Internal helpers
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

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors, clamped to [0, 1]."""
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        sim = float(np.dot(a, b) / (norm_a * norm_b))
        return max(0.0, min(1.0, sim))

    @staticmethod
    def _iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
        """Compute IoU between two [x1,y1,x2,y2] boxes."""
        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])
        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])

        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_a = max(
            (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]), 1e-6
        )
        area_b = max(
            (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]), 1e-6
        )
        union = area_a + area_b - inter
        return float(inter / union) if union > 0 else 0.0

    # ------------------------------------------------------------------
    def reset(self):
        """Clear all scoring state."""
        self.history.clear()
        self._expected_jersey = None
        self._reference_embedding = None
        self._consecutive_low = 0
        self._consecutive_visible = 0
        self._prev_bbox = None
        self._smoothed_composite = None
