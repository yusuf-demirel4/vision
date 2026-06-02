"""
Central configuration for the Multimodal Basketball Video Tracker.
All tunable parameters live here.
"""

import os

# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
# Florence-2 and YOLO will both run on CPU by default.
# Set DEVICE = "cuda" if a GPU is available and desired.
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------------
# YOLO Detection
# ---------------------------------------------------------------------------
YOLO_MODEL = "yolo11n.pt"            # Nano model — fast on CPU
YOLO_CONF_THRESHOLD = 0.25
YOLO_CLASSES = [0, 32]               # COCO: 0 = person, 32 = sports ball

# ---------------------------------------------------------------------------
# Florence-2 VLM (Target Grounding — initial lock ONLY)
# ---------------------------------------------------------------------------
FLORENCE_MODEL = "microsoft/Florence-2-base"
FLORENCE_TASK = "<CAPTION_TO_PHRASE_GROUNDING>"

# ---------------------------------------------------------------------------
# BoT-SORT Tracker (replaces ByteTrack)
# ---------------------------------------------------------------------------
TRACKER_TYPE = "botsort"
TRACKER_YAML = os.path.join(os.path.dirname(__file__), "botsort.yaml")

# Legacy ByteTrack params — kept for reference / fallback
TRACK_ACTIVATION_THRESHOLD = 0.25
LOST_TRACK_BUFFER = 60               # increased for sports occlusions
MINIMUM_MATCHING_THRESHOLD = 0.8     # IoU threshold for matching
MINIMUM_CONSECUTIVE_FRAMES = 1

# ---------------------------------------------------------------------------
# VLM → YOLO Matching
# ---------------------------------------------------------------------------
VLM_YOLO_IOU_THRESHOLD = 0.3         # minimum IoU to accept a VLM↔YOLO match

# ---------------------------------------------------------------------------
# Performance
# ---------------------------------------------------------------------------
USE_FP16 = True                       # FP16 inference when CUDA available
FRAME_SKIP_INTERVAL = 2              # detect every N frames, interpolate between

# ---------------------------------------------------------------------------
# Jersey OCR (EasyOCR)
# ---------------------------------------------------------------------------
OCR_ENGINE = "easyocr"
OCR_CONFIDENCE_THRESHOLD = 0.3
OCR_RUN_INTERVAL = 15                # run OCR every N frames (not every frame)
TORSO_CROP_RATIO = 0.5               # upper 50% of bbox for torso region

# ---------------------------------------------------------------------------
# Pose Estimation (YOLOv8-pose)
# ---------------------------------------------------------------------------
POSE_MODEL = "yolov8n-pose.pt"       # nano pose model
POSE_ENABLED = True
POSE_CONF_THRESHOLD = 0.5
POSE_RUN_INTERVAL = 1                # run pose every N frames

# ---------------------------------------------------------------------------
# Confidence Scoring + Recovery
# ---------------------------------------------------------------------------
CONFIDENCE_RECOVERY_THRESHOLD = 0.3   # below this → target may be lost
CONFIDENCE_RECOVERY_INTERVAL = 10     # N consecutive low frames → trigger ReID recovery
REID_SIMILARITY_THRESHOLD = 0.6       # minimum cosine similarity for ReID match
REID_EMBEDDING_UPDATE_RATE = 0.1      # EMA blend factor for reference update

# Confidence tier thresholds
CONFIDENCE_TIER_STABLE = 0.60         # ≥ this → STABLE (reliable tracking)
CONFIDENCE_TIER_WARNING = 0.40        # ≥ this → WARNING (may be drifting)
CONFIDENCE_TIER_CRITICAL = 0.20       # ≥ this → CRITICAL (likely wrong)
                                      # <  CRITICAL → LOST
CONFIDENCE_EMA_ALPHA = 0.30           # EMA smoothing (0→1, higher = more responsive)

# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
TRACE_LENGTH = 100                    # past positions drawn by TraceAnnotator
HEATMAP_RADIUS = 40
HEATMAP_OPACITY = 0.2
HEATMAP_KERNEL_SIZE = 25
BBOX_THICKNESS = 2

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
