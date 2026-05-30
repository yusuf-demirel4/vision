"""
jersey_ocr.py — Jersey number detection via EasyOCR.

Crops the torso region from each tracked player's bounding box, applies
grayscale + histogram equalization, and runs EasyOCR with a digit-only
allowlist.  Results are cached per tracker_id to avoid redundant OCR calls.
"""

from typing import Dict, Optional

import cv2
import numpy as np
import supervision as sv

import config


class JerseyOCR:
    """
    Detects jersey numbers inside player bounding boxes using EasyOCR.

    The OCR reader is loaded lazily on first use.  Once a number is
    successfully detected for a tracker_id, it is cached and returned
    on subsequent frames without re-running OCR.
    """

    def __init__(self):
        self._reader = None
        self._cache: Dict[int, str] = {}

    # ------------------------------------------------------------------
    # Lazy loading — EasyOCR reader is heavy, only load on first use
    # ------------------------------------------------------------------
    def _load_model(self):
        """Load the EasyOCR reader if not already loaded."""
        if self._reader is not None:
            return
        import easyocr

        use_gpu = config.DEVICE == "cuda"
        print(f"🔢 [JerseyOCR] Loading EasyOCR reader (gpu={use_gpu}) ...")
        self._reader = easyocr.Reader(["en"], gpu=use_gpu)
        print("🔢 [JerseyOCR] Reader loaded.")

    # ------------------------------------------------------------------
    def detect_number(
        self, frame: np.ndarray, bbox: np.ndarray
    ) -> Optional[str]:
        """
        Detect a jersey number from a single bounding-box crop.

        Args:
            frame: Full BGR frame (H, W, 3).
            bbox:  Bounding box as [x1, y1, x2, y2] (pixel coords).

        Returns:
            Digit string (e.g. ``"23"``) if a confident detection is found,
            or ``None``.
        """
        self._load_model()

        h, w = frame.shape[:2]
        x1, y1, x2, y2 = (
            max(0, int(bbox[0])),
            max(0, int(bbox[1])),
            min(w, int(bbox[2])),
            min(h, int(bbox[3])),
        )

        if x2 <= x1 or y2 <= y1:
            return None

        crop = frame[y1:y2, x1:x2]

        # --- Keep only the upper portion (torso region) ----------------
        crop_h = crop.shape[0]
        torso_h = int(crop_h * config.TORSO_CROP_RATIO)
        if torso_h < 5:
            return None
        torso = crop[:torso_h, :]

        # --- Grayscale + histogram equalization ------------------------
        gray = cv2.cvtColor(torso, cv2.COLOR_BGR2GRAY)
        enhanced = cv2.equalizeHist(gray)

        # --- Run EasyOCR (digits only) ---------------------------------
        try:
            results = self._reader.readtext(
                enhanced,
                allowlist="0123456789",
                detail=1,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"🔢 [JerseyOCR] OCR error: {exc}")
            return None

        if not results:
            return None

        # Pick the result with the highest confidence
        best_text: Optional[str] = None
        best_conf: float = 0.0
        for _bbox_pts, text, conf in results:
            if conf > best_conf:
                best_conf = conf
                best_text = text

        if best_conf < config.OCR_CONFIDENCE_THRESHOLD or best_text is None:
            return None

        # Sanitise — keep only digit characters
        digits = "".join(ch for ch in best_text if ch.isdigit())
        return digits if digits else None

    # ------------------------------------------------------------------
    def detect_all(
        self, frame: np.ndarray, detections: sv.Detections
    ) -> Dict[int, str]:
        """
        Run jersey-number detection for every tracked detection.

        For tracker_ids that already have a cached number, OCR is
        skipped and the cached value is returned instead.

        Args:
            frame:      Full BGR frame.
            detections: Supervision detections with ``tracker_id`` set.

        Returns:
            Dict mapping ``tracker_id → jersey_number`` for every
            detection where a number was found (or cached).
        """
        results: Dict[int, str] = {}

        if detections.tracker_id is None or len(detections) == 0:
            return results

        for idx in range(len(detections)):
            tracker_id = int(detections.tracker_id[idx])

            # Use cache when available
            if tracker_id in self._cache:
                results[tracker_id] = self._cache[tracker_id]
                continue

            number = self.detect_number(frame, detections.xyxy[idx])
            if number is not None:
                self._cache[tracker_id] = number
                results[tracker_id] = number
                print(
                    f"🔢 [JerseyOCR] Tracker #{tracker_id} → jersey #{number}"
                )

        return results

    # ------------------------------------------------------------------
    def get_cached(self, tracker_id: int) -> Optional[str]:
        """
        Retrieve the cached jersey number for a tracker_id.

        Args:
            tracker_id: ByteTrack tracker identifier.

        Returns:
            Cached jersey number string, or ``None`` if not yet detected.
        """
        return self._cache.get(tracker_id)

    # ------------------------------------------------------------------
    def clear_cache(self) -> None:
        """Clear all cached jersey numbers."""
        self._cache.clear()
        print("🔢 [JerseyOCR] Cache cleared.")
