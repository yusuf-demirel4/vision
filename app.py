"""
app.py — Gradio UI for the Multimodal Basketball Video Tracker.

Full pipeline:
  upload video → click/text target → BoT-SORT + ReID track
  → jersey OCR → pose estimation → confidence scoring
  → ReID recovery → annotated video + analytics

Architecture:
  - Florence-2: initial target selection ONLY
  - ReID embeddings: all future recovery / relock
  - Composite confidence: detection + tracker + OCR + ReID
"""

import os
import sys
import time
import traceback

import gradio as gr
import numpy as np
import supervision as sv

# Ensure project root is on the path so `config` and `core` resolve.
sys.path.insert(0, os.path.dirname(__file__))

import config
from core.video_io import (
    extract_first_frame,
    frame_generator,
    get_video_info,
    write_video,
)
from core.detector_tracker import YOLODetectorTracker
from core.target_locker import TargetLocker
from core.visualizer import Visualizer
from core.stats import StatsCollector
from core.confidence_scorer import ConfidenceScorer
from core.reid_recovery import ReIDRecovery
from core.vlm_recovery import VLMRecoveryManager


# ── Lazy imports for optional modules (may not be installed yet) ──────────
def _get_jersey_ocr():
    """Lazy import for jersey OCR (requires easyocr)."""
    try:
        from core.jersey_ocr import JerseyOCR
        return JerseyOCR()
    except ImportError:
        print("[app] ⚠️  easyocr not installed — jersey OCR disabled")
        return None


def _get_pose_estimator():
    """Lazy import for pose estimation (requires yolov8-pose model)."""
    if not config.POSE_ENABLED:
        return None
    try:
        from core.pose_estimator import PoseEstimator
        return PoseEstimator()
    except ImportError:
        print("[app] ⚠️  Pose estimator not available — pose disabled")
        return None


def _get_pose_stats(video_info):
    """Lazy import for pose stats collector."""
    try:
        from core.pose_stats import PoseStatsCollector
        return PoseStatsCollector(video_info)
    except ImportError:
        return None


# ── Singleton-ish model holders (avoid reloading between runs) ────────────
_detector_tracker: YOLODetectorTracker = None
_locker: TargetLocker = None


def _get_detector_tracker() -> YOLODetectorTracker:
    global _detector_tracker
    if _detector_tracker is None:
        _detector_tracker = YOLODetectorTracker()
    return _detector_tracker


def _get_locker() -> TargetLocker:
    global _locker
    if _locker is None:
        _locker = TargetLocker()
    return _locker


# ── Click-to-select helper ────────────────────────────────────────────────
def on_video_upload(video_path):
    """Extract and return the first frame when a video is uploaded."""
    if not video_path:
        return None
    try:
        frame = extract_first_frame(video_path)
        # Convert BGR → RGB for Gradio display
        import cv2
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return rgb
    except Exception:
        return None


def on_frame_click(frame_image, evt: gr.SelectData):
    """
    When user clicks on the first frame, return the click coordinates.
    These will be used to find the closest detection and lock target.
    """
    if evt is None:
        return None
    x, y = evt.index
    return f"__CLICK__{x},{y}"


# ── Main processing function ──────────────────────────────────────────────
def process_video(video_path: str, prompt: str, start_time: float = 0.0, end_time: float = 0.0, progress=gr.Progress()):
    """
    End-to-end pipeline:
      ingest → detect → lock target (VLM or click)
      → BoT-SORT + ReID track → jersey OCR → pose
      → confidence scoring → ReID recovery → annotate → stats.

    Args:
        video_path: Path to the uploaded MP4.
        prompt: User text description OR "__CLICK__x,y" for click-select.
        start_time: Seconds to skip from the start of the video.
        end_time: Seconds to stop processing at (0 = until the end).

    Returns:
        (output_video_path, stats_dict, log_text, confidence_plot_data)
    """
    if not video_path:
        return None, None, "⚠️  Please upload a video.", None
    if not prompt or not prompt.strip():
        return None, None, "⚠️  Please enter a text prompt or click on a player.", None

    log_lines = []

    def log(msg: str):
        log_lines.append(msg)
        print(msg)

    t0 = time.time()

    # ── 1. Video metadata ────────────────────────────────────────────
    video_info = get_video_info(video_path)
    total_frames = video_info.total_frames or 0
    log(
        f"📹 Video: {video_info.width}x{video_info.height}, "
        f"{video_info.fps:.1f} fps, {total_frames} frames"
    )

    # ── 2. Extract first frame ───────────────────────────────────────
    first_frame = extract_first_frame(video_path)
    log("🖼️  First frame extracted.")

    # ── 3. Initialize components ─────────────────────────────────────
    dt = _get_detector_tracker()
    dt.reset()

    # Initial detection on frame 0 (no tracking yet)
    frame0_detections = dt.detect(first_frame)
    log(f"🔍 YOLO found {len(frame0_detections)} objects in frame 0.")

    if len(frame0_detections) == 0:
        return None, None, "\n".join(log_lines + ["❌ No objects detected in the first frame."]), None

    # Initial tracked detections on frame 0 (starts tracker state)
    tracked_frame0 = dt.track_first_frame(first_frame)
    log(
        f"🆔 BoT-SORT assigned IDs: "
        f"{list(tracked_frame0.tracker_id) if tracked_frame0.tracker_id is not None else '(none)'}"
    )

    # ── 4. Lock target ───────────────────────────────────────────────
    is_click_select = prompt.strip().startswith("__CLICK__")

    if is_click_select:
        # Click-to-select: find closest detection to click point
        coords = prompt.strip().replace("__CLICK__", "").split(",")
        click_x, click_y = float(coords[0]), float(coords[1])
        log(f"🖱️  Click-to-select at ({click_x:.0f}, {click_y:.0f})")

        target_id = _click_select_target(
            click_x, click_y, tracked_frame0
        )

        if target_id is None:
            return None, None, "\n".join(
                log_lines + ["❌ No player found near click point."]
            ), None

        log(f"✅ Target locked via click → tracker_id = {target_id}")
    else:
        # Text prompt → Florence-2 VLM grounding
        log(f'🎯 Grounding prompt: "{prompt}" ...')
        locker = _get_locker()
        target_id = locker.lock_target(
            first_frame, prompt, frame0_detections, tracked_frame0
        )

        if target_id is None:
            return None, None, "\n".join(
                log_lines
                + ["❌ Could not lock target. Try a different prompt or click on the player."]
            ), None

        log(f"✅ Target locked via VLM → tracker_id = {target_id}")

    # ── 5. Capture reference identity & init recovery ────────────────
    # ReID embedding for future recovery (used as fallback or for clicks)
    confidence = ConfidenceScorer()
    reid_recovery = ReIDRecovery()
    reid_recovery.set_embedding_fn(YOLODetectorTracker._compute_appearance_embedding)

    vlm_recovery = None
    if not prompt.startswith("__CLICK__"):
        vlm_recovery = VLMRecoveryManager(
            target_locker=_get_locker(),
            original_prompt=prompt,
            cooldown_frames=config.CONFIDENCE_RECOVERY_INTERVAL * 2,
            max_retries=3
        )
        log("🔒 VLM Recovery Manager initialized (text prompt detected).")

    target_mask = tracked_frame0.tracker_id == target_id
    if np.any(target_mask):
        target_bbox = tracked_frame0.xyxy[target_mask][0]
        ref_embedding = dt.get_reid_embedding(first_frame, target_bbox)
        if ref_embedding is not None:
            reid_recovery.set_reference(ref_embedding, target_bbox)
            confidence.set_reference(reid_embedding=ref_embedding)
            log("🔒 ReID reference embedding captured.")

    # ── 6. Initialize optional modules ───────────────────────────────
    jersey_ocr = _get_jersey_ocr()
    pose_estimator = _get_pose_estimator()
    pose_stats = _get_pose_stats(video_info) if pose_estimator else None

    # ── 7. Process all frames ────────────────────────────────────────
    visualizer = Visualizer()
    stats = StatsCollector(video_info)
    annotated_frames = []

    # Reset tracker for clean processing
    dt.reset()

    frame_times = []
    current_jersey = None

    for idx, frame in frame_generator(video_path, start_time, end_time):
        frame_t0 = time.time()

        # --- Frame skip: interpolate on skipped frames ----------------
        if config.FRAME_SKIP_INTERVAL > 1 and idx % config.FRAME_SKIP_INTERVAL != 0:
            # On skipped frames, reuse last tracked detections
            # (BoT-SORT with persist=True handles this internally)
            tracked = dt.track(frame)
        else:
            tracked = dt.track(frame)

        # --- Jersey OCR (periodic) ------------------------------------
        if jersey_ocr and idx % config.OCR_RUN_INTERVAL == 0:
            try:
                if tracked.tracker_id is not None:
                    t_mask = tracked.tracker_id == target_id
                    if np.any(t_mask):
                        t_bbox = tracked.xyxy[t_mask][0]
                        jersey_num = jersey_ocr.detect_number(frame, t_bbox)
                        if jersey_num is not None:
                            current_jersey = jersey_num
                            if not confidence._expected_jersey:
                                confidence.set_reference(jersey_number=jersey_num)
                                log(f"🔢 Jersey number detected: #{jersey_num}")
            except Exception:
                pass  # OCR failure is non-fatal

        # --- Pose estimation (periodic) --------------------------------
        target_keypoints = None
        if pose_estimator and idx % config.POSE_RUN_INTERVAL == 0:
            try:
                pose_result = pose_estimator.estimate(frame)
                if tracked.tracker_id is not None:
                    t_mask = tracked.tracker_id == target_id
                    if np.any(t_mask):
                        t_bbox = tracked.xyxy[t_mask][0]
                        target_keypoints = pose_estimator.get_target_pose(
                            pose_result, t_bbox
                        )
                if pose_stats and target_keypoints is not None:
                    pose_stats.update(target_keypoints, idx)
            except Exception:
                pass  # Pose failure is non-fatal

        # --- Confidence scoring ----------------------------------------
        current_embedding = None
        if tracked.tracker_id is not None:
            t_mask = tracked.tracker_id == target_id
            if np.any(t_mask):
                t_bbox = tracked.xyxy[t_mask][0]
                current_embedding = YOLODetectorTracker._compute_appearance_embedding(
                    frame[
                        max(0, int(t_bbox[1])):min(frame.shape[0], int(t_bbox[3])),
                        max(0, int(t_bbox[0])):min(frame.shape[1], int(t_bbox[2]))
                    ]
                )

                # Update reference embedding with EMA
                reid_recovery.update_reference(
                    frame, t_bbox,
                    blend_factor=config.REID_EMBEDDING_UPDATE_RATE,
                )

        frame_score = confidence.score(
            frame_idx=idx,
            detections=tracked,
            target_id=target_id,
            current_jersey=current_jersey,
            current_embedding=current_embedding,
        )

        # --- Target recovery (if confidence low) -----------------------
        if confidence.needs_recovery():
            log(f"⚠️  Frame {idx}: Confidence {frame_score.level.value} — attempting recovery...")
            new_id = None
            
            # Try Florence-2 VLM recovery first if available
            if vlm_recovery is not None:
                new_id = vlm_recovery.attempt_recovery(
                    frame=frame,
                    yolo_detections=frame_detections,
                    tracked_detections=tracked,
                    current_frame_idx=idx
                )
            
            # Fallback to ReID if VLM failed or unavailable (e.g. click mode)
            if new_id is None:
                log(f"🔄 Attempting ReID recovery fallback...")
                new_id = reid_recovery.attempt_recovery(frame, tracked, target_id)
                
            if new_id is not None:
                log(f"🔄 Recovery SUCCESS: switching target_id {target_id} → {new_id}")
                target_id = new_id
                confidence.reset_recovery_counter()
                
        if vlm_recovery:
            vlm_recovery.tick()

        # --- Stats + visualization -------------------------------------
        stats.update(tracked, target_id)
        annotated = visualizer.annotate(
            frame, tracked, target_id,
            jersey_number=current_jersey,
            confidence_score=frame_score.composite,
        )
        annotated_frames.append(annotated)

        # --- Progress reporting ----------------------------------------
        frame_time = time.time() - frame_t0
        frame_times.append(frame_time)

        if total_frames > 0:
            pct = (idx + 1) / total_frames
            fps = 1.0 / frame_time if frame_time > 0 else 0
            eta = (total_frames - idx - 1) * np.mean(frame_times)
            progress(pct, desc=f"Frame {idx+1}/{total_frames} | {fps:.1f} FPS | ETA {eta:.0f}s")

        if idx % 30 == 0:
            avg_fps = 1.0 / np.mean(frame_times) if frame_times else 0
            log(f"   ⏳ Frame {idx}/{total_frames} ({avg_fps:.1f} FPS)")

    log(f"   ✅ Processed {len(annotated_frames)} frames.")

    # ── 8. Write output video ────────────────────────────────────────
    output_path = os.path.join(
        config.OUTPUT_DIR,
        f"tracked_{int(time.time())}.mp4",
    )
    write_video(annotated_frames, video_info, output_path)
    log(f"💾 Output saved: {output_path}")

    # ── 9. Compute stats ─────────────────────────────────────────────
    results = stats.compute()

    # Add confidence scoring summary
    results["confidence"] = confidence.get_summary()
    results["reid_recoveries"] = recovery.recovery_count

    # Add pose stats if available
    if pose_stats:
        results["pose"] = pose_stats.compute()

    # Add jersey info
    if current_jersey:
        results["jersey_number"] = current_jersey

    elapsed = time.time() - t0
    avg_fps = len(annotated_frames) / elapsed if elapsed > 0 else 0
    log(f"⏱️  Total processing time: {elapsed:.1f}s ({avg_fps:.1f} avg FPS)")
    results["processing_time_s"] = round(elapsed, 1)
    results["avg_fps"] = round(avg_fps, 1)

    # Confidence timeline data for plotting
    timeline = confidence.get_confidence_timeline()

    return output_path, results, "\n".join(log_lines), timeline


# ── Click-select helper ──────────────────────────────────────────────────
def _click_select_target(
    click_x: float, click_y: float, detections: sv.Detections
) -> int:
    """
    Find the detection closest to the click point.

    Returns:
        tracker_id of the closest detection, or None.
    """
    if detections.tracker_id is None or len(detections) == 0:
        return None

    best_dist = float("inf")
    best_tid = None

    for bbox, tid in zip(detections.xyxy, detections.tracker_id):
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        # Check if click is inside the bbox
        inside = x1 <= click_x <= x2 and y1 <= click_y <= y2

        dist = ((cx - click_x) ** 2 + (cy - click_y) ** 2) ** 0.5

        if inside:
            # Prefer clicks inside a bbox (use negative dist to prioritize)
            dist = -1.0 / (dist + 1)

        if dist < best_dist:
            best_dist = dist
            best_tid = int(tid)

    return best_tid


# ── Gradio UI ─────────────────────────────────────────────────────────────
def build_ui() -> gr.Blocks:
    """Construct the Gradio Blocks interface — Flat Design system."""

    css = """
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700;800&display=swap');

    /* ═══════════════════════════════════════════════════════
       FLAT DESIGN SYSTEM — Zero Shadows, Bold Color Blocks
       ═══════════════════════════════════════════════════════ */

    /* ── Reset & Global ──────────────────────────── */
    *, *::before, *::after {
        box-shadow: none !important;
        text-shadow: none !important;
    }

    body, .gradio-container {
        font-family: 'Outfit', sans-serif !important;
        background: #FFFFFF !important;
        color: #111827 !important;
    }
    .gradio-container {
        max-width: 1280px !important;
        margin: 0 auto !important;
    }

    /* ── Hero Header ──────────────────────────────── */
    #hero-section {
        background: #3B82F6 !important;
        position: relative;
        overflow: hidden;
        padding: 3rem 2rem 2.5rem 2rem;
        text-align: center;
    }
    /* Geometric decoration — large circle top-right */
    #hero-section::before {
        content: '';
        position: absolute;
        top: -80px;
        right: -80px;
        width: 300px;
        height: 300px;
        border-radius: 50%;
        background: rgba(255,255,255,0.08);
        pointer-events: none;
    }
    /* Geometric decoration — rotated square bottom-left */
    #hero-section::after {
        content: '';
        position: absolute;
        bottom: -30px;
        left: 40px;
        width: 120px;
        height: 120px;
        background: rgba(255,255,255,0.06);
        transform: rotate(45deg);
        pointer-events: none;
    }
    #hero-section h1 {
        font-family: 'Outfit', sans-serif !important;
        font-size: 3rem !important;
        font-weight: 800 !important;
        color: #FFFFFF !important;
        letter-spacing: -0.02em !important;
        line-height: 1.1 !important;
        margin-bottom: 0.5rem !important;
        position: relative;
        z-index: 1;
    }
    #hero-section p {
        color: rgba(255,255,255,0.85) !important;
        font-size: 1.05rem !important;
        font-weight: 500 !important;
        letter-spacing: 0.3px !important;
        margin-bottom: 1rem !important;
        position: relative;
        z-index: 1;
    }

    /* ── Status Badges ────────────────────────────── */
    .status-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 6px;
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin: 2px 3px;
        position: relative;
        z-index: 1;
    }
    .badge-active {
        background: #10B981 !important;
        color: #FFFFFF !important;
        border: none !important;
    }
    .badge-info {
        background: rgba(255,255,255,0.2) !important;
        color: #FFFFFF !important;
        border: 2px solid rgba(255,255,255,0.4) !important;
    }

    /* ── Section Panels ───────────────────────────── */
    .flat-panel {
        background: #FFFFFF !important;
        border: none !important;
        border-radius: 0 !important;
        padding: 24px 24px !important;
        margin-bottom: 0 !important;
    }
    .flat-panel-muted {
        background: #F3F4F6 !important;
        border: none !important;
        border-radius: 0 !important;
        padding: 24px 24px !important;
        margin-bottom: 0 !important;
    }

    /* ── All Gradio Blocks: kill shadows & borders ─── */
    .gr-block, .gr-box, .gr-panel, .gr-form,
    .gr-input-label, .gr-padded {
        background: transparent !important;
        border: none !important;
        border-radius: 6px !important;
        box-shadow: none !important;
    }

    /* ── Process Button ───────────────────────────── */
    #process-btn {
        background: #3B82F6 !important;
        color: #FFFFFF !important;
        font-family: 'Outfit', sans-serif !important;
        font-weight: 700 !important;
        font-size: 1.15rem !important;
        letter-spacing: 0.02em !important;
        border: none !important;
        border-radius: 6px !important;
        padding: 18px 36px !important;
        transition: all 0.2s ease !important;
        cursor: pointer !important;
    }
    #process-btn:hover {
        background: #2563EB !important;
        transform: scale(1.03) !important;
    }
    #process-btn:active {
        transform: scale(0.98) !important;
    }

    /* ── Inputs ────────────────────────────────────── */
    textarea, input[type="text"], .gr-text-input {
        background: #F3F4F6 !important;
        border: 2px solid transparent !important;
        border-radius: 6px !important;
        color: #111827 !important;
        font-family: 'Outfit', sans-serif !important;
        font-weight: 400 !important;
        padding: 12px 16px !important;
        transition: all 0.2s ease !important;
    }
    textarea:focus, input[type="text"]:focus, .gr-text-input:focus {
        background: #FFFFFF !important;
        border: 2px solid #3B82F6 !important;
        outline: none !important;
    }

    /* ── Radio Buttons ─────────────────────────────── */
    .gr-radio label, .gr-check-radio label {
        font-family: 'Outfit', sans-serif !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        color: #111827 !important;
    }

    /* ── Labels & Typography ───────────────────────── */
    .gr-form > label > span,
    .gr-block > label > span,
    .label-wrap > span {
        font-family: 'Outfit', sans-serif !important;
        font-weight: 700 !important;
        font-size: 0.8rem !important;
        text-transform: uppercase !important;
        letter-spacing: 0.08em !important;
        color: #6B7280 !important;
    }
    .gr-block-label, .gr-input-label {
        font-family: 'Outfit', sans-serif !important;
    }
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif !important;
        font-weight: 800 !important;
        letter-spacing: -0.02em !important;
        color: #111827 !important;
    }
    .prose h3 {
        font-size: 1.1rem !important;
        font-weight: 800 !important;
        margin-bottom: 0.75rem !important;
    }
    .prose li {
        font-size: 0.9rem !important;
        color: #374151 !important;
    }
    .prose strong {
        color: #111827 !important;
    }

    /* ── Markdown blocks ──────────────────────────── */
    .prose {
        font-family: 'Outfit', sans-serif !important;
    }

    /* ── Section header ───────────────────────────── */
    .section-title {
        font-family: 'Outfit', sans-serif;
        font-weight: 800;
        font-size: 1.3rem;
        letter-spacing: -0.02em;
        color: #111827;
        margin-bottom: 1rem;
        padding-bottom: 0.75rem;
        border-bottom: 3px solid #E5E7EB;
    }

    /* ── Video containers ─────────────────────────── */
    .gr-video, .gr-image {
        border-radius: 8px !important;
        border: 2px solid #E5E7EB !important;
        overflow: hidden !important;
        background: #F9FAFB !important;
    }

    /* ── JSON Output ──────────────────────────────── */
    #stats-output {
        border-radius: 6px !important;
        overflow: hidden !important;
        border: 2px solid #E5E7EB !important;
    }
    #stats-output .json-holder {
        background: #F9FAFB !important;
        color: #111827 !important;
    }

    /* ── Log Output ───────────────────────────────── */
    #log-box textarea {
        font-family: 'JetBrains Mono', 'Fira Code', monospace !important;
        font-size: 0.82rem !important;
        line-height: 1.7 !important;
        color: #111827 !important;
        background: #F3F4F6 !important;
        border: 2px solid #E5E7EB !important;
        border-radius: 6px !important;
    }

    /* ── Tab Styling ──────────────────────────────── */
    .tab-nav {
        border-bottom: 3px solid #E5E7EB !important;
    }
    .tab-nav button {
        font-family: 'Outfit', sans-serif !important;
        font-weight: 700 !important;
        font-size: 0.82rem !important;
        text-transform: uppercase !important;
        letter-spacing: 0.06em !important;
        color: #9CA3AF !important;
        border: none !important;
        border-bottom: 3px solid transparent !important;
        border-radius: 0 !important;
        padding: 10px 16px !important;
        margin-bottom: -3px !important;
        transition: all 0.2s ease !important;
        background: transparent !important;
    }
    .tab-nav button:hover {
        color: #3B82F6 !important;
    }
    .tab-nav button.selected {
        color: #3B82F6 !important;
        border-bottom: 3px solid #3B82F6 !important;
        background: transparent !important;
    }

    /* ── Click hint ────────────────────────────────── */
    .click-hint {
        text-align: center;
        color: #9CA3AF;
        font-family: 'Outfit', sans-serif;
        font-size: 0.85rem;
        font-weight: 500;
        padding: 12px;
        background: #F3F4F6;
        border-radius: 6px;
        margin-top: 8px;
    }

    /* ── Footer ────────────────────────────────────── */
    #footer-bar {
        background: #111827;
        color: rgba(255,255,255,0.5);
        font-family: 'Outfit', sans-serif;
        font-size: 0.75rem;
        font-weight: 500;
        text-align: center;
        padding: 1rem;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }

    /* ── Config card ──────────────────────────────── */
    .config-card {
        background: #F3F4F6 !important;
        border-radius: 8px !important;
        padding: 20px !important;
        border: none !important;
    }

    /* ── Stack info block ─────────────────────────── */
    .stack-info {
        background: #F3F4F6;
        border-radius: 6px;
        padding: 16px 20px;
        margin-top: 12px;
    }
    .stack-info h4 {
        font-size: 0.75rem !important;
        font-weight: 700 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.08em !important;
        color: #6B7280 !important;
        margin-bottom: 8px !important;
    }
    .stack-info ul {
        list-style: none;
        padding: 0;
        margin: 0;
    }
    .stack-info li {
        font-size: 0.85rem;
        color: #374151;
        padding: 3px 0;
        font-weight: 500;
    }
    .stack-info li strong {
        color: #111827;
    }
    """

    # ── Flat Design Theme (Light Only) ────────────────────────────
    custom_theme = gr.themes.Base(
        primary_hue=gr.themes.colors.blue,
        secondary_hue=gr.themes.colors.emerald,
        neutral_hue=gr.themes.colors.gray,
        font=[gr.themes.GoogleFont("Outfit"), "ui-sans-serif", "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
    ).set(
        # ── Backgrounds: Pure flat white ──
        body_background_fill="#FFFFFF",
        body_text_color="#111827",
        block_background_fill="#FFFFFF",
        block_border_width="0px",
        block_border_color="transparent",
        block_label_background_fill="transparent",
        block_label_text_color="#6B7280",
        block_label_text_weight="700",
        block_title_text_color="#111827",
        block_radius="6px",
        # ── Panels ──
        panel_background_fill="#F3F4F6",
        # ── Inputs ──
        input_background_fill="#F3F4F6",
        # ── Buttons ──
        button_primary_background_fill="#3B82F6",
        button_primary_text_color="#FFFFFF",
        button_secondary_background_fill="#F3F4F6",
        button_secondary_text_color="#111827",
        # ── Shadows: NONE ──
        block_shadow="none",
    )

    with gr.Blocks(
        title="Vision — Sports Intelligence Tracker",
    ) as demo:
        # Hidden state
        click_coords = gr.State(value=None)
        timeline_data = gr.State(value=None)

        # ══════════════════════════════════════════════════════════
        #  HERO HEADER — Primary blue color block with geometric decor
        # ══════════════════════════════════════════════════════════
        gr.HTML(
            """
            <div id="hero-section">
                <h1>Vision</h1>
                <p>
                    BoT-SORT + ReID &bull; Jersey OCR &bull; Pose Estimation &bull; Adaptive Recovery
                </p>
                <div>
                    <span class="status-badge badge-active">ReID Active</span>
                    <span class="status-badge badge-active">BoT-SORT</span>
                    <span class="status-badge badge-info">FP16</span>
                    <span class="status-badge badge-info">OCR</span>
                    <span class="status-badge badge-info">Pose</span>
                </div>
            </div>
            """
        )

        # ══════════════════════════════════════════════════════════
        #  INPUT SECTION — White panel
        # ══════════════════════════════════════════════════════════
        with gr.Row(elem_classes=["flat-panel"]):
            # LEFT: Video upload + click-to-select
            with gr.Column(scale=5):
                gr.HTML('<div class="section-title">📂 Source Video</div>')
                video_input = gr.Video(
                    label="Upload Video (.mp4)",
                    format="mp4",
                    elem_id="video-input",
                    height=320,
                )
                first_frame_display = gr.Image(
                    label="Click on a Player to Select",
                    interactive=True,
                    visible=False,
                    height=280,
                    elem_id="frame-click",
                )
                gr.HTML(
                    '<div class="click-hint">'
                    "Upload a video, then click on a player OR enter a text prompt."
                    "</div>"
                )

            # RIGHT: Target configuration
            with gr.Column(scale=4):
                gr.HTML('<div class="section-title">🎯 Target Configuration</div>')

                target_mode = gr.Radio(
                    choices=["Text Prompt", "Click to Select"],
                    value="Text Prompt",
                    label="Selection Mode",
                    elem_id="target-mode",
                )
                prompt_input = gr.Textbox(
                    label="Target Prompt",
                    placeholder='e.g. "player wearing red jersey number 8"',
                    lines=3,
                    elem_id="prompt-input",
                )
                
                with gr.Row():
                    start_time_input = gr.Number(label="Start Time (s)", value=0.0, minimum=0.0)
                    end_time_input = gr.Number(label="End Time (s)", value=0.0, minimum=0.0, info="0 = till the end")

                process_btn = gr.Button(
                    "Process Video →",
                    variant="primary",
                    elem_id="process-btn",
                )

                gr.HTML(
                    """
                    <div class="stack-info">
                        <h4>Active Stack</h4>
                        <ul>
                            <li><strong>Tracker:</strong> BoT-SORT with ReID</li>
                            <li><strong>Recovery:</strong> ReID embeddings (no VLM)</li>
                            <li><strong>OCR:</strong> EasyOCR (digits)</li>
                            <li><strong>Pose:</strong> YOLOv8n-pose</li>
                            <li><strong>Perf:</strong> FP16 + skip-2</li>
                        </ul>
                    </div>
                    """
                )

        # ══════════════════════════════════════════════════════════
        #  OUTPUT SECTION — Muted gray panel for contrast
        # ══════════════════════════════════════════════════════════
        with gr.Row(elem_classes=["flat-panel-muted"]):
            # LEFT: Video output
            with gr.Column(scale=5):
                gr.HTML('<div class="section-title">🎬 Tracked Output</div>')
                video_output = gr.Video(
                    label="Tracked Output Video",
                    interactive=False,
                    elem_id="video-output",
                    height=440,
                )

            # RIGHT: Analytics tabs
            with gr.Column(scale=5):
                gr.HTML('<div class="section-title">📊 Analytics</div>')
                with gr.Tabs():
                    with gr.TabItem("Stats"):
                        stats_output = gr.JSON(
                            label="Tracking Analytics",
                            elem_id="stats-output",
                        )

                    with gr.TabItem("Confidence"):
                        confidence_plot = gr.Plot(
                            label="Confidence Timeline",
                            elem_id="confidence-plot",
                        )

                    with gr.TabItem("Log"):
                        log_output = gr.Textbox(
                            label="Processing Console",
                            lines=15,
                            interactive=False,
                            elem_id="log-box",
                        )

        # ── Footer ────────────────────────────────────────────
        gr.HTML(
            '<div id="footer-bar">'
            "Vision &mdash; Semi-Professional Sports Analytics &bull; "
            "BoT-SORT + ReID + OCR + Pose"
            "</div>"
        )

        # ══════════════════════════════════════════════════════════
        #  WIRING
        # ══════════════════════════════════════════════════════════
        video_input.change(
            fn=on_video_upload,
            inputs=[video_input],
            outputs=[first_frame_display],
        )

        def toggle_mode(mode):
            return (
                gr.update(visible=mode == "Click to Select"),
                gr.update(visible=mode == "Text Prompt"),
            )

        target_mode.change(
            fn=toggle_mode,
            inputs=[target_mode],
            outputs=[first_frame_display, prompt_input],
        )

        first_frame_display.select(
            fn=on_frame_click,
            inputs=[first_frame_display],
            outputs=[prompt_input],
        )

        def _on_process(video_path, prompt, start_t, end_t):
            output_video, stats, log_text, timeline = process_video(
                video_path, prompt, start_t, end_t
            )
            conf_plot = None
            if timeline and timeline.get("frame_indices"):
                try:
                    conf_plot = _make_confidence_plot(timeline)
                except Exception:
                    pass
            return output_video, stats, log_text, conf_plot

        process_btn.click(
            fn=_on_process,
            inputs=[video_input, prompt_input, start_time_input, end_time_input],
            outputs=[video_output, stats_output, log_output, confidence_plot],
        )

    return demo, custom_theme, css


def _make_confidence_plot(timeline: dict):
    """Generate a flat-design matplotlib plot of all confidence signals."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9, 4), facecolor="#FFFFFF")
        ax.set_facecolor("#FFFFFF")

        frames = timeline["frame_indices"]
        composite = timeline["composite"]
        detection = timeline["detection_conf"]
        reid = timeline["reid_similarity"]

        # New signals (graceful fallback for old timelines)
        bbox_stab = timeline.get("bbox_stability", [])
        track_age = timeline.get("track_age", [])

        # ── Primary: smoothed composite (bold) ────────────────────
        ax.plot(frames, composite, color="#3B82F6", linewidth=2.5,
                label="Composite (smoothed)", solid_capstyle="round")

        # ── Raw composite (faint) ─────────────────────────────────
        raw = timeline.get("composite_raw", [])
        if raw:
            ax.plot(frames, raw, color="#93C5FD", linewidth=1.0,
                    label="Composite (raw)", alpha=0.4)

        # ── Sub-signals ───────────────────────────────────────────
        ax.plot(frames, detection, color="#10B981", linewidth=1.2,
                label="Detection", alpha=0.6)
        ax.plot(frames, reid, color="#F59E0B", linewidth=1.2,
                label="ReID", alpha=0.6)
        if bbox_stab:
            ax.plot(frames, bbox_stab, color="#8B5CF6", linewidth=1.0,
                    label="Bbox Stability", alpha=0.5)
        if track_age:
            ax.plot(frames, track_age, color="#EC4899", linewidth=1.0,
                    label="Track Age", alpha=0.5)

        # ── Tier threshold bands ──────────────────────────────────
        ax.axhspan(
            config.CONFIDENCE_TIER_STABLE, 1.05,
            alpha=0.04, color="#10B981", label="_nolegend_"
        )
        ax.axhspan(
            config.CONFIDENCE_TIER_WARNING, config.CONFIDENCE_TIER_STABLE,
            alpha=0.04, color="#F59E0B", label="_nolegend_"
        )
        ax.axhspan(
            config.CONFIDENCE_TIER_CRITICAL, config.CONFIDENCE_TIER_WARNING,
            alpha=0.04, color="#EF4444", label="_nolegend_"
        )

        # ── Recovery threshold line ───────────────────────────────
        ax.axhline(
            y=config.CONFIDENCE_RECOVERY_THRESHOLD,
            color="#EF4444", linestyle="--", linewidth=1.0,
            label="Recovery Threshold",
        )

        # ── Lost-frame markers ────────────────────────────────────
        lost_frames = [
            f for f, v in zip(frames, timeline["target_visible"]) if not v
        ]
        if lost_frames:
            ax.scatter(
                lost_frames, [0.02] * len(lost_frames),
                color="#EF4444", s=14, marker="|",
                label="Target Lost",
            )

        ax.set_xlabel("Frame", color="#6B7280", fontsize=9,
                       fontfamily="Outfit", fontweight="bold")
        ax.set_ylabel("Score", color="#6B7280", fontsize=9,
                       fontfamily="Outfit", fontweight="bold")
        ax.set_title("Tracking Confidence Engine", color="#111827",
                      fontsize=12, fontweight="bold", fontfamily="Outfit")
        ax.tick_params(colors="#9CA3AF", labelsize=8)
        ax.set_ylim(-0.05, 1.05)
        ax.legend(
            loc="lower right", fontsize=6, ncol=2,
            facecolor="#F3F4F6", edgecolor="#E5E7EB",
            labelcolor="#374151", framealpha=1.0,
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_color("#E5E7EB")
        ax.spines["left"].set_color("#E5E7EB")

        plt.tight_layout()
        return fig

    except ImportError:
        return None


# ── Entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    demo, custom_theme, css = build_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        theme=custom_theme,
        css=css,
    )
