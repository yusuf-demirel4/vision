"""
vlm_recovery.py — Florence-2 VLM-based target recovery system.

When tracking confidence drops below a critical threshold, this module
uses the original text prompt to rerun Florence-2 grounding, rematch
the bounding box to YOLO, and relock the tracker ID.

Features:
- Cooldown frames: Prevents spamming recovery attempts on consecutive frames.
- Retry limit: Caps the total number of VLM recoveries per video to avoid infinite loops and save compute.
- Identity drift prevention: Re-grounding directly from the prompt guarantees we don't drift onto visually similar targets.
"""

from typing import Optional

import numpy as np
import supervision as sv

from core.target_locker import TargetLocker
import config

class VLMRecoveryManager:
    """Manages Florence-2 based target recovery with limits and cooldowns."""

    def __init__(
        self, 
        target_locker: TargetLocker, 
        original_prompt: str,
        cooldown_frames: int = 30,
        max_retries: int = 5
    ):
        self._locker = target_locker
        self._prompt = original_prompt
        self._cooldown_frames = cooldown_frames
        self._max_retries = max_retries
        
        self._recovery_count = 0
        self._frames_since_last_recovery = cooldown_frames  # Start ready
        
    def attempt_recovery(
        self, 
        frame: np.ndarray, 
        yolo_detections: sv.Detections, 
        tracked_detections: sv.Detections,
        current_frame_idx: int
    ) -> Optional[int]:
        """
        Attempt to recover the target using Florence-2 grounding.
        
        Returns:
            The new tracker_id if successful, or None if failed/cooldown.
        """
        # 1. Check retry limit
        if self._recovery_count >= self._max_retries:
            print(f"[VLMRecovery] ❌ Recovery retry limit reached ({self._max_retries}). Aborting.")
            return None
            
        # 2. Check cooldown
        if self._frames_since_last_recovery < self._cooldown_frames:
            print(f"[VLMRecovery] ⏳ In cooldown ({self._frames_since_last_recovery}/{self._cooldown_frames} frames). Skipping.")
            return None
            
        print(f"[VLMRecovery] 🔄 Triggering Florence-2 recovery for prompt: '{self._prompt}'")
        
        # 3. Rerun Florence grounding, rematch bbox, relock ID
        new_id = self._locker.lock_target(
            frame=frame,
            prompt=self._prompt,
            yolo_detections=yolo_detections,
            tracked_detections=tracked_detections
        )
        
        if new_id is not None:
            self._recovery_count += 1
            self._frames_since_last_recovery = 0  # Reset cooldown
            print(f"[VLMRecovery] ✅ Recovery successful! Relocked to tracker_id={new_id}. (Attempt {self._recovery_count}/{self._max_retries})")
            return new_id
        else:
            # If VLM failed to find the target, apply a small penalty cooldown to prevent spamming
            # the VLM on every single frame while the target is genuinely off-screen.
            self._frames_since_last_recovery = self._cooldown_frames // 2
            print(f"[VLMRecovery] ❌ Recovery failed. Target not found by VLM. (Penalty cooldown applied)")
            return None
            
    def tick(self):
        """Advance the cooldown timer by one frame. Must be called every frame."""
        self._frames_since_last_recovery += 1

    @property
    def recovery_count(self) -> int:
        return self._recovery_count
