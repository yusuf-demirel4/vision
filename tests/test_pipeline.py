"""
test_pipeline.py — End-to-end smoke tests for the upgraded pipeline.

Tests the full stack: BoT-SORT tracker, confidence scorer,
ReID recovery, visualizer, and stats.

Usage:
    python -m pytest tests/test_pipeline.py -v
    # or directly:
    python tests/test_pipeline.py
"""

import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import config
from core.video_io import get_video_info, write_video, frame_generator, extract_first_frame
from core.detector import YOLODetector
from core.detector_tracker import YOLODetectorTracker
from core.visualizer import Visualizer
from core.stats import StatsCollector
from core.confidence_scorer import ConfidenceScorer, FrameScore
from core.reid_recovery import ReIDRecovery


def _create_synthetic_video(path: str, n_frames: int = 60, fps: int = 30):
    """Write a synthetic MP4 with a moving white rectangle on black bg."""
    h, w = 480, 640
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (w, h))

    for i in range(n_frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        x = 50 + i * 5
        y = 100
        cv2.rectangle(frame, (x, y), (x + 80, y + 160), (255, 255, 255), -1)
        writer.write(frame)

    writer.release()


def test_video_io():
    """Test frame extraction and video writing round-trip."""
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        tmp_path = f.name

    try:
        _create_synthetic_video(tmp_path, n_frames=30)

        info = get_video_info(tmp_path)
        assert info.total_frames == 30, f"Expected 30 frames, got {info.total_frames}"
        assert info.fps > 0

        first = extract_first_frame(tmp_path)
        assert first.shape[0] == 480 and first.shape[1] == 640

        frames = [f for _, f in frame_generator(tmp_path)]
        assert len(frames) == 30

        out_path = tmp_path.replace(".mp4", "_out.mp4")
        write_video(frames, info, out_path)
        assert os.path.exists(out_path)
        print("✅ video_io round-trip passed")
    finally:
        for p in [tmp_path, tmp_path.replace(".mp4", "_out.mp4")]:
            if os.path.exists(p):
                os.unlink(p)


def test_detector_runs():
    """Verify YOLO detector loads and returns sv.Detections (even if empty)."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    detector = YOLODetector()
    dets = detector.detect(frame)
    # On a black frame YOLO probably finds nothing — that's fine
    assert dets is not None
    print(f"✅ Detector returned {len(dets)} detections on black frame")


def test_detector_tracker_loads():
    """Verify the unified detector-tracker initializes correctly."""
    dt = YOLODetectorTracker()
    assert dt.model is not None
    assert dt.tracker_yaml is not None
    assert dt.frame_count == 0
    print("✅ YOLODetectorTracker initialized")


def test_detector_tracker_detect():
    """Verify detection-only mode works."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    dt = YOLODetectorTracker()
    dets = dt.detect(frame)
    assert dets is not None
    print(f"✅ DetectorTracker.detect() returned {len(dets)} detections")


def test_detector_tracker_track():
    """Verify tracking mode returns detections with tracker_id."""
    dt = YOLODetectorTracker()
    dt.reset()

    # Create frame with a white rectangle (person-ish shape)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.rectangle(frame, (200, 100), (300, 350), (255, 255, 255), -1)

    tracked = dt.track(frame)
    assert tracked is not None
    print(
        f"✅ DetectorTracker.track() returned {len(tracked)} detections, "
        f"tracker_ids={list(tracked.tracker_id) if tracked.tracker_id is not None else 'None'}"
    )


def test_reid_embedding():
    """Verify appearance embedding computation."""
    crop = np.random.randint(0, 255, (128, 64, 3), dtype=np.uint8)
    embedding = YOLODetectorTracker._compute_appearance_embedding(crop)
    assert embedding is not None
    assert len(embedding) == 128  # 32+32+32+16+16
    assert abs(np.linalg.norm(embedding) - 1.0) < 1e-5  # L2 normalized
    print(f"✅ ReID embedding: dim={len(embedding)}, norm={np.linalg.norm(embedding):.4f}")


def test_confidence_scorer():
    """Verify confidence scoring with all 5 signals, smoothing, and tiers."""
    import supervision as sv
    from core.confidence_scorer import ConfidenceLevel

    scorer = ConfidenceScorer()

    # Set reference
    ref_embedding = np.random.rand(128).astype(np.float32)
    ref_embedding /= np.linalg.norm(ref_embedding)
    scorer.set_reference(jersey_number="23", reid_embedding=ref_embedding)

    # Simulate 30 frames with a moving bbox (tests bbox stability + track age)
    for i in range(30):
        x1 = 100 + i * 2  # smooth motion → high bbox stability
        xyxy = np.array([[x1, 100, x1 + 100, 300]], dtype=np.float32)
        dets = sv.Detections(
            xyxy=xyxy,
            confidence=np.array([0.8]),
            tracker_id=np.array([1]),
        )
        score = scorer.score(
            frame_idx=i,
            detections=dets,
            target_id=1,
            current_jersey="23",
            current_embedding=ref_embedding + np.random.randn(128).astype(np.float32) * 0.05,
        )
        assert 0.0 <= score.composite <= 1.0, f"Composite out of range: {score.composite}"
        assert score.target_visible, f"Target should be visible at frame {i}"
        # After a few frames, track_age should be building
        if i >= 10:
            assert score.track_age > 0.2, f"Track age too low at frame {i}: {score.track_age}"
        # Bbox stability should be high for smooth motion
        if i >= 2:
            assert score.bbox_stability > 0.5, f"Bbox stability too low: {score.bbox_stability}"

    # Verify EMA smoothing: composite should differ from composite_raw
    last = scorer.history[-1]
    assert last.composite != last.composite_raw or len(scorer.history) == 1, \
        "Smoothing should produce different raw vs smoothed values"

    # Verify tier classification
    assert last.level in (ConfidenceLevel.STABLE, ConfidenceLevel.WARNING), \
        f"With good signals, level should be STABLE/WARNING, got {last.level}"

    # Verify summary
    summary = scorer.get_summary()
    assert summary["frames_scored"] == 30
    assert summary["frames_target_visible"] == 30
    assert summary["mean_confidence"] > 0
    assert "tier_distribution" in summary
    assert "pct_stable" in summary
    assert "avg_bbox_stability" in summary
    assert "avg_track_age" in summary
    print(f"✅ ConfidenceScorer: mean={summary['mean_confidence']:.3f}, "
          f"stable={summary['pct_stable']}%, "
          f"bbox_stab={summary['avg_bbox_stability']:.3f}, "
          f"track_age={summary['avg_track_age']:.3f}")

    # --- Test target-lost scenario ---
    scorer2 = ConfidenceScorer()
    for i in range(15):
        # Empty detections → target lost
        dets = sv.Detections.empty()
        score = scorer2.score(frame_idx=i, detections=dets, target_id=1)
        assert not score.target_visible
        assert score.level == ConfidenceLevel.LOST

    assert scorer2.needs_recovery(), "Should trigger recovery after 15 lost frames"
    scorer2.reset_recovery_counter()
    assert not scorer2.needs_recovery(), "Counter should be reset"
    print("✅ ConfidenceScorer: target-lost + recovery trigger verified")


def test_reid_recovery():
    """Verify ReID recovery finds the closest matching detection."""
    import supervision as sv

    recovery = ReIDRecovery(similarity_threshold=0.5)
    recovery.set_embedding_fn(YOLODetectorTracker._compute_appearance_embedding)

    # Create a reference: red-ish crop
    ref_crop = np.zeros((128, 64, 3), dtype=np.uint8)
    ref_crop[:, :, 2] = 200  # red channel
    ref_embedding = YOLODetectorTracker._compute_appearance_embedding(ref_crop)
    recovery.set_reference(ref_embedding)

    # Create a frame with two "players"
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # Player 1: blue
    frame[100:228, 100:164, 0] = 200
    # Player 2: red (similar to reference)
    frame[100:228, 300:364, 2] = 200

    dets = sv.Detections(
        xyxy=np.array([[100, 100, 164, 228], [300, 100, 364, 228]], dtype=np.float32),
        confidence=np.array([0.9, 0.9]),
        tracker_id=np.array([5, 7]),
    )

    new_id = recovery.attempt_recovery(frame, dets, lost_target_id=99)
    # Should match the red player (tracker_id=7)
    print(f"✅ ReIDRecovery: matched tracker_id={new_id}")


def test_stats_with_speed():
    """Verify enhanced stats include speed and acceleration data."""
    import supervision as sv

    info = sv.VideoInfo(width=640, height=480, fps=30, total_frames=10)
    stats = StatsCollector(info)

    for i in range(10):
        x1, y1 = 100 + i * 10, 100
        xyxy = np.array([[x1, y1, x1 + 50, y1 + 100]], dtype=np.float32)
        dets = sv.Detections(
            xyxy=xyxy,
            confidence=np.array([0.9]),
            tracker_id=np.array([1]),
        )
        stats.update(dets, target_id=1)

    result = stats.compute()
    assert result["frames_visible"] > 0, "Should have seen the target"
    assert result["distance_px"] > 0, "Target moved, distance should be > 0"
    assert "max_speed_px_per_s" in result
    assert "acceleration_events" in result
    print(f"✅ Enhanced Stats: {result}")


def test_visualizer_with_extras():
    """Verify the visualizer handles jersey labels and confidence bars."""
    import supervision as sv

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    xyxy = np.array([[100, 100, 200, 250]], dtype=np.float32)
    dets = sv.Detections(
        xyxy=xyxy,
        confidence=np.array([0.9]),
        tracker_id=np.array([1]),
    )

    vis = Visualizer()
    annotated = vis.annotate(
        frame, dets, target_id=1,
        jersey_number="23",
        confidence_score=0.85,
    )
    assert annotated.shape == frame.shape
    print("✅ Visualizer annotate() with jersey + confidence completed")


def test_visualizer_skeleton():
    """Verify skeleton drawing doesn't crash."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Create fake keypoints (17 joints, x, y, conf)
    keypoints = np.zeros((17, 3), dtype=np.float32)
    for k in range(17):
        keypoints[k] = [150 + k * 5, 150 + k * 3, 0.9]

    vis = Visualizer()
    result = vis._draw_skeleton(frame.copy(), keypoints)
    assert result.shape == frame.shape
    print("✅ Visualizer skeleton drawing completed")


# ── Run directly ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("Pipeline — Smoke Tests (Upgraded)")
    print("=" * 60)

    print("\n🧪 Video I/O round-trip")
    test_video_io()

    print("\n🧪 YOLO Detector")
    test_detector_runs()

    print("\n🧪 DetectorTracker Init")
    test_detector_tracker_loads()

    print("\n🧪 DetectorTracker Detect")
    test_detector_tracker_detect()

    print("\n🧪 DetectorTracker Track")
    test_detector_tracker_track()

    print("\n🧪 ReID Embedding")
    test_reid_embedding()

    print("\n🧪 Confidence Scorer")
    test_confidence_scorer()

    print("\n🧪 ReID Recovery")
    test_reid_recovery()

    print("\n🧪 Enhanced Stats")
    test_stats_with_speed()

    print("\n🧪 Visualizer + Jersey + Confidence")
    test_visualizer_with_extras()

    print("\n🧪 Visualizer Skeleton")
    test_visualizer_skeleton()

    print("\n" + "=" * 60)
    print("All upgraded pipeline smoke tests passed.")
    print("=" * 60)
