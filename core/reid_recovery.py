"""
reid_recovery.py — ReID-based target re-locking.

When the confidence scorer detects that the tracked target has been
lost or its identity has drifted, this module uses appearance
embeddings (not Florence-2 VLM) to re-identify the correct player.

Why ReID instead of Florence re-grounding?
  - Faster: ~1ms vs ~500ms per re-lock
  - Cheaper: no VLM inference cost
  - Frame consistent: same feature space as the tracker
  - No latency spike: doesn't stall the pipeline

Flow:
  Florence-2 → initial target select (frame 0 only)
  ReID → all future recovery / relock
"""

from typing import Optional, Tuple

import numpy as np
import supervision as sv

import config


class ReIDRecovery:
    """
    Re-identifies a lost target by comparing appearance embeddings
    of all current detections against a stored reference embedding.
    """

    def __init__(self, similarity_threshold: float = None):
        self._reference_embedding: Optional[np.ndarray] = None
        self._reference_bbox: Optional[np.ndarray] = None
        self._similarity_threshold = (
            similarity_threshold
            or getattr(config, "REID_SIMILARITY_THRESHOLD", 0.6)
        )
        self._recovery_count = 0
        self._compute_embedding = None  # will be set via set_embedding_fn

    # ------------------------------------------------------------------
    def set_reference(
        self,
        embedding: np.ndarray,
        bbox: Optional[np.ndarray] = None,
    ):
        """
        Store the reference embedding captured at initial target lock.

        Args:
            embedding: ReID feature vector for the target player.
            bbox: Optional reference bounding box [x1, y1, x2, y2].
        """
        self._reference_embedding = embedding
        self._reference_bbox = bbox
        print(
            f"[ReIDRecovery] 🎯 Reference stored "
            f"(embedding dim={len(embedding)})"
        )

    # ------------------------------------------------------------------
    def set_embedding_fn(self, fn):
        """
        Register the function used to compute embeddings from crops.

        This should be ``YOLODetectorTracker._compute_appearance_embedding``
        or equivalent.

        Args:
            fn: Callable(crop: np.ndarray) → np.ndarray
        """
        self._compute_embedding = fn

    # ------------------------------------------------------------------
    def attempt_recovery(
        self,
        frame: np.ndarray,
        detections: sv.Detections,
        lost_target_id: int,
    ) -> Optional[int]:
        """
        Try to re-identify the target among current detections.

        Compares the appearance embedding of each detection to the
        stored reference.  Returns the tracker_id of the best match
        if it exceeds the similarity threshold.

        Args:
            frame: Current BGR frame.
            detections: All tracked detections in the current frame.
            lost_target_id: The tracker_id that was lost.

        Returns:
            New tracker_id to adopt, or None if no match found.
        """
        if self._reference_embedding is None:
            print("[ReIDRecovery] ⚠️  No reference embedding — cannot recover")
            return None

        if self._compute_embedding is None:
            print("[ReIDRecovery] ⚠️  No embedding function set")
            return None

        if detections.tracker_id is None or len(detections) == 0:
            return None

        best_sim = 0.0
        best_tid = None

        for i, (bbox, tid) in enumerate(
            zip(detections.xyxy, detections.tracker_id)
        ):
            # Skip the lost ID — it may still be assigned to a wrong person
            if tid == lost_target_id:
                continue

            # Crop detection region
            x1, y1, x2, y2 = map(int, bbox)
            x1, y1 = max(0, x1), max(0, y1)
            x2 = min(frame.shape[1], x2)
            y2 = min(frame.shape[0], y2)
            crop = frame[y1:y2, x1:x2]

            if crop.size == 0:
                continue

            # Compute appearance embedding
            embedding = self._compute_embedding(crop)
            sim = self._cosine_similarity(self._reference_embedding, embedding)

            if sim > best_sim:
                best_sim = sim
                best_tid = int(tid)

        if best_sim >= self._similarity_threshold:
            self._recovery_count += 1
            print(
                f"[ReIDRecovery] ✅ Recovery #{self._recovery_count}: "
                f"matched tracker_id={best_tid} "
                f"(similarity={best_sim:.3f} ≥ {self._similarity_threshold})"
            )
            return best_tid

        print(
            f"[ReIDRecovery] ❌ No match above threshold "
            f"(best={best_sim:.3f} < {self._similarity_threshold})"
        )
        return None

    # ------------------------------------------------------------------
    def update_reference(
        self,
        frame: np.ndarray,
        target_bbox: np.ndarray,
        blend_factor: float = 0.1,
    ):
        """
        Gradually update the reference embedding with a new observation.

        Uses exponential moving average to adapt to appearance changes
        (e.g., lighting shifts, sweat) while preserving the original
        identity signature.

        Args:
            frame: Current BGR frame.
            target_bbox: Current target bounding box [x1, y1, x2, y2].
            blend_factor: How much of the new embedding to blend in.
                          Lower = more stable, higher = more adaptive.
        """
        if self._reference_embedding is None or self._compute_embedding is None:
            return

        x1, y1, x2, y2 = map(int, target_bbox)
        x1, y1 = max(0, x1), max(0, y1)
        x2 = min(frame.shape[1], x2)
        y2 = min(frame.shape[0], y2)
        crop = frame[y1:y2, x1:x2]

        if crop.size == 0:
            return

        new_embedding = self._compute_embedding(crop)

        # EMA update: reference = (1 - α) * reference + α * new
        self._reference_embedding = (
            (1 - blend_factor) * self._reference_embedding
            + blend_factor * new_embedding
        )

        # Re-normalize
        norm = np.linalg.norm(self._reference_embedding)
        if norm > 0:
            self._reference_embedding /= norm

    # ------------------------------------------------------------------
    @property
    def recovery_count(self) -> int:
        """Total number of successful recoveries performed."""
        return self._recovery_count

    # ------------------------------------------------------------------
    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two vectors, clamped to [0, 1]."""
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        sim = float(np.dot(a, b) / (norm_a * norm_b))
        return max(0.0, min(1.0, sim))

    # ------------------------------------------------------------------
    def reset(self):
        """Clear all recovery state."""
        self._reference_embedding = None
        self._reference_bbox = None
        self._recovery_count = 0
