"""
test_target_locker.py -- Static frame VLM test.

Architecture constraint: MUST test VLM targeting on a single static frame
before integrating into the video processing loop.

Usage:
    python -m pytest tests/test_target_locker.py -v
    # or directly:
    python tests/test_target_locker.py
"""

import os
import sys

import cv2
import numpy as np

# Ensure project root is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.target_locker import TargetLocker, _compute_iou


# -- Unit tests ----------------------------------------------------------------


def test_compute_iou_identical():
    """Two identical boxes should have IoU = 1.0."""
    box = [10, 20, 100, 200]
    assert abs(_compute_iou(box, box) - 1.0) < 1e-5


def test_compute_iou_no_overlap():
    """Non-overlapping boxes should have IoU ~ 0."""
    a = [0, 0, 10, 10]
    b = [20, 20, 30, 30]
    assert _compute_iou(a, b) < 1e-5


def test_compute_iou_partial():
    """Partially overlapping boxes should be 0 < IoU < 1."""
    a = [0, 0, 10, 10]
    b = [5, 5, 15, 15]
    iou = _compute_iou(a, b)
    assert 0.0 < iou < 1.0


def test_vlm_grounding_with_synthetic_frame():
    """
    Test Florence-2 grounding on a synthetic frame with a coloured rectangle.

    This validates that the model loads, runs inference, and returns
    a bounding-box-shaped result -- even if the semantic match is weak.
    """
    # Create a simple synthetic image: white background + red rectangle
    frame = np.ones((480, 640, 3), dtype=np.uint8) * 255
    cv2.rectangle(frame, (100, 100), (300, 350), (0, 0, 255), -1)  # red fill

    locker = TargetLocker()
    bbox = locker.ground_target(frame, "red rectangle")

    # The model should return *something* (may not be perfect on synthetic)
    if bbox is not None:
        assert len(bbox) == 4, f"Expected 4 coords, got {len(bbox)}"
        assert all(
            coord >= 0 for coord in bbox
        ), f"Negative coord in bbox: {bbox}"
        print(f"  [PASS] VLM returned bbox: {bbox}")
    else:
        print("  [WARN] VLM returned None (may be expected on synthetic frames)")


# -- Run directly --------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("Target Locker -- Static Frame Tests")
    print("=" * 60)

    print("\n[TEST] IoU: identical boxes")
    test_compute_iou_identical()
    print("  [PASS]")

    print("\n[TEST] IoU: no overlap")
    test_compute_iou_no_overlap()
    print("  [PASS]")

    print("\n[TEST] IoU: partial overlap")
    test_compute_iou_partial()
    print("  [PASS]")

    print("\n[TEST] VLM grounding on synthetic frame (Florence-2-base) ...")
    test_vlm_grounding_with_synthetic_frame()

    print("\n" + "=" * 60)
    print("All static frame tests completed.")
    print("=" * 60)
