"""
target_locker.py — Florence-2 VLM target identification.

Uses Florence-2-base with <CAPTION_TO_PHRASE_GROUNDING> to locate a target
described by a text prompt in the first frame, then matches the VLM
bounding box to the closest YOLO detection via IoU.
"""

from typing import List, Optional, Tuple

import cv2
import numpy as np
import supervision as sv
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

import config


def _compute_iou(box_a: List[float], box_b: List[float]) -> float:
    """
    Compute Intersection-over-Union between two [x1, y1, x2, y2] boxes.
    """
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])

    return inter / (area_a + area_b - inter + 1e-6)


class TargetLocker:
    """
    Bridges a user's text prompt to a ByteTrack tracker_id.

    Pipeline (on frame 0):
      1. Florence-2 grounds the text prompt → VLM bounding box
      2. IoU matching maps VLM bbox → closest YOLO detection
      3. Returns the tracker_id assigned by ByteTrack to that detection
    """

    def __init__(self):
        self._model = None
        self._processor = None

    # ------------------------------------------------------------------
    # Lazy loading — model is heavy, only load on first use
    # ------------------------------------------------------------------
    def _load_model(self):
        if self._model is not None:
            return
        print(f"[TargetLocker] Loading {config.FLORENCE_MODEL} on {config.DEVICE} ...")
        self._model = AutoModelForCausalLM.from_pretrained(
            config.FLORENCE_MODEL,
            trust_remote_code=True,
        ).eval()

        # Move to device (CPU or CUDA)
        if config.DEVICE == "cuda":
            self._model = self._model.to("cuda")

        self._processor = AutoProcessor.from_pretrained(
            config.FLORENCE_MODEL,
            trust_remote_code=True,
        )
        print("[TargetLocker] Model loaded.")

    # ------------------------------------------------------------------
    def ground_target(
        self, frame: np.ndarray, prompt: str
    ) -> Optional[List[float]]:
        """
        Run Florence-2 CAPTION_TO_PHRASE_GROUNDING on a single frame.

        Args:
            frame: BGR numpy array (H, W, 3).
            prompt: User description, e.g. "player wearing number 8".

        Returns:
            Best bounding box [x1, y1, x2, y2] in pixel coords, or None.
        """
        self._load_model()

        # Convert BGR (OpenCV) → RGB → PIL
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)

        # Explicitly resize to square (768x768) as expected by Florence-2,
        # because transformers 5.9.0 AutoProcessor doesn't apply it correctly.
        orig_size = (pil_image.width, pil_image.height)
        pil_image_resized = pil_image.resize((768, 768), Image.Resampling.BILINEAR)

        task_prompt = f"{config.FLORENCE_TASK}{prompt}"

        inputs = self._processor(
            text=task_prompt,
            images=pil_image_resized,
            return_tensors="pt",
        )

        # Move tensors to the model's device and dtype
        device = next(self._model.parameters()).device
        dtype = next(self._model.parameters()).dtype
        inputs = {k: v.to(device=device, dtype=dtype if v.dtype in (torch.float32, torch.float64) else v.dtype) for k, v in inputs.items()}

        with torch.no_grad():
            generated_ids = self._model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=1024,
                num_beams=3,
            )

        generated_text = self._processor.batch_decode(
            generated_ids, skip_special_tokens=False
        )[0]

        results = self._processor.post_process_generation(
            generated_text,
            task=config.FLORENCE_TASK,
            image_size=orig_size,
        )

        grounding = results.get(config.FLORENCE_TASK, {})
        bboxes = grounding.get("bboxes", [])

        if not bboxes:
            print(f"[TargetLocker] VLM found no match for: '{prompt}'")
            return None

        # Return the first (highest-confidence) bounding box
        return bboxes[0]

    # ------------------------------------------------------------------
    def match_to_yolo(
        self,
        vlm_bbox: List[float],
        yolo_detections: sv.Detections,
    ) -> Optional[int]:
        """
        Find the YOLO detection index with the highest IoU to *vlm_bbox*.

        Returns:
            Index into yolo_detections, or None if no match above threshold.
        """
        if len(yolo_detections) == 0:
            return None

        best_iou = 0.0
        best_idx = None

        for i, yolo_box in enumerate(yolo_detections.xyxy):
            iou = _compute_iou(vlm_bbox, yolo_box.tolist())
            if iou > best_iou:
                best_iou = iou
                best_idx = i

        if best_iou < config.VLM_YOLO_IOU_THRESHOLD:
            print(
                f"[TargetLocker] Best IoU {best_iou:.3f} is below "
                f"threshold {config.VLM_YOLO_IOU_THRESHOLD}"
            )
            return None

        print(f"[TargetLocker] Matched YOLO detection #{best_idx} (IoU={best_iou:.3f})")
        return best_idx

    # ------------------------------------------------------------------
    def lock_target(
        self,
        frame: np.ndarray,
        prompt: str,
        yolo_detections: sv.Detections,
        tracked_detections: sv.Detections,
    ) -> Optional[int]:
        """
        Full target-locking pipeline for frame 0.

        1. Ground the text prompt with Florence-2 → VLM bbox
        2. Match VLM bbox to YOLO detections via IoU
        3. Return the tracker_id from tracked_detections at that index

        Args:
            frame: First frame (BGR numpy array).
            prompt: User text description.
            yolo_detections: Raw YOLO detections (before tracking).
            tracked_detections: Same detections after ByteTrack update
                                (with tracker_id assigned).

        Returns:
            tracker_id (int), or None if locking failed.
        """
        # Step 1: VLM grounding
        vlm_bbox = self.ground_target(frame, prompt)
        if vlm_bbox is None:
            return None

        # Step 2: IoU match to YOLO
        match_idx = self.match_to_yolo(vlm_bbox, yolo_detections)
        if match_idx is None:
            return None

        # Step 3: Look up tracker_id
        # After ByteTrack update the number/order of detections may differ
        # from the raw YOLO detections, so we match by bbox IoU again.
        matched_yolo_box = yolo_detections.xyxy[match_idx].tolist()

        best_iou = 0.0
        target_id = None
        for i, tracked_box in enumerate(tracked_detections.xyxy):
            iou = _compute_iou(matched_yolo_box, tracked_box.tolist())
            if iou > best_iou:
                best_iou = iou
                target_id = tracked_detections.tracker_id[i]

        if target_id is not None:
            print(f"[TargetLocker] 🎯 Locked target tracker_id = {target_id}")
        else:
            print("[TargetLocker] ⚠️  Could not resolve tracker_id")

        return int(target_id) if target_id is not None else None
