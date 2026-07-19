"""
Improved Employee Monitoring System - Version 2.0

Key Improvements:
1. Confidence-weighted state determination
2. Better motion fallback mechanism
3. Temporal consistency enforcement
4. Ensemble voting (HAR + Motion)
5. Smart state filtering

CRITICAL ISSUES FIXED:
- Low confidence predictions now properly handled
- Rapid action changes smoothed with temporal window
- Motion-based fallback more aggressive when HAR uncertain
- State transitions validated before commitment
"""

from __future__ import annotations

import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, List, TYPE_CHECKING

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, SiglipForImageClassification
from ultralytics import YOLO

if TYPE_CHECKING:
    from utils import StateLogger

# ============================================================================
# CONFIGURATION - IMPROVED THRESHOLDS
# ============================================================================

WORKING_LABELS = {
    "clapping",
    "using_laptop",
    "calling",
    "texting",
    "hugging",
    "running",
    "coding",
    "writing",
}

IDLE_LABELS = {
    "sitting",
    "sleeping",
    "laughing",
    "listening_to_music",
    "drinking",
    "eating",
    "standing",
}

ABSENT_LABELS = {
    "unknown",
    "no_person",
}

STATE_COLORS: Dict[str, Tuple[int, int, int]] = {
    "WORKING": (0, 220, 0),
    "IDLE": (0, 165, 255),
    "ABSENT": (0, 0, 255),
}

# Improved thresholds
CONFIDENCE_MIN_THRESHOLD = 0.50  # Absolute minimum
CONFIDENCE_WORKING_THRESHOLD = 0.60  # Higher confidence needed for WORKING
CONFIDENCE_FALLBACK_THRESHOLD = 0.40  # Below this, use motion fallback
MOTION_THRESHOLD_WORKING = 0.05  # Motion indicates working
MOTION_THRESHOLD_IDLE = 0.02  # Less motion indicates idle


@dataclass
class ROIState:
    x1: int = 0
    y1: int = 0
    x2: int = 0
    y2: int = 0
    drawing: bool = False
    ready: bool = False

    def bounds(self) -> Tuple[int, int, int, int]:
        return (
            min(self.x1, self.x2),
            min(self.y1, self.y2),
            max(self.x1, self.x2),
            max(self.y1, self.y2),
        )

    def contains_bbox_center(self, bbox_xyxy: np.ndarray) -> bool:
        rx1, ry1, rx2, ry2 = self.bounds()
        cx = float(bbox_xyxy[0] + bbox_xyxy[2]) / 2.0
        cy = float(bbox_xyxy[1] + bbox_xyxy[3]) / 2.0
        return rx1 < cx < rx2 and ry1 < cy < ry2


class ImprovedEmployeeMonitor:
    """Version 2.0 with enhanced confidence handling and temporal smoothing."""

    def __init__(
        self,
        yolo_weights: str = "yolo11m-pose.pt",
        har_model_name: str = "./models/HAR",
        conf_thres: float = 0.5,
        absent_timeout_sec: float = 30.0,
        motion_threshold: float = 0.03,
        smooth_window: int = 30,  # Increased from 12 to 30 for better smoothing
        device: Optional[str] = None,
        logger: Optional[StateLogger] = None,
        verbose: bool = False,
    ) -> None:
        self.conf_thres = conf_thres
        self.absent_timeout_sec = absent_timeout_sec
        self.motion_threshold = motion_threshold
        self.logger = logger
        self.verbose = verbose
        
        # NEW: Confidence thresholds
        self.conf_working_threshold = CONFIDENCE_WORKING_THRESHOLD
        self.conf_fallback_threshold = CONFIDENCE_FALLBACK_THRESHOLD
        self.motion_working = MOTION_THRESHOLD_WORKING
        self.motion_idle = MOTION_THRESHOLD_IDLE

        # Device selection
        requested_device = (device or "").strip().lower()
        if not requested_device:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        elif requested_device.startswith("cuda") and not torch.cuda.is_available():
            print("[WARN] CUDA requested but not available. Falling back to CPU.")
            self.device = "cpu"
        else:
            self.device = requested_device

        self.yolo = YOLO(yolo_weights)
        self.har_model = SiglipForImageClassification.from_pretrained(har_model_name).to(self.device)
        self.har_processor = AutoImageProcessor.from_pretrained(har_model_name)
        self.har_model.eval()

        self.roi = ROIState()
        self.last_state = "ABSENT"
        self.absent_since: Optional[float] = time.time()
        self.prev_pose_keypoints: Optional[np.ndarray] = None
        
        # NEW: Track recent state history and confidence for ensemble voting
        self.state_history = deque(maxlen=max(3, smooth_window))
        self.confidence_history = deque(maxlen=smooth_window)
        self.motion_history = deque(maxlen=smooth_window)
        
        self.frame_count = 0

    def reset_session_state(self) -> None:
        """Reset mutable per-video state for safe monitor reuse."""
        self.roi = ROIState()
        self.last_state = "ABSENT"
        self.absent_since = time.time()
        self.prev_pose_keypoints = None
        self.state_history.clear()
        self.confidence_history.clear()
        self.motion_history.clear()
        self.frame_count = 0

    def mouse_callback(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.roi.x1, self.roi.y1 = x, y
            self.roi.x2, self.roi.y2 = x, y
            self.roi.drawing = True
            self.roi.ready = False
        elif event == cv2.EVENT_MOUSEMOVE and self.roi.drawing:
            self.roi.x2, self.roi.y2 = x, y
        elif event == cv2.EVENT_LBUTTONUP:
            self.roi.x2, self.roi.y2 = x, y
            self.roi.drawing = False
            self.roi.ready = True

    def classify_action(self, crop_bgr: np.ndarray) -> Tuple[str, float]:
        """Extract action from person crop with confidence."""
        img = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        inputs = self.har_processor(images=img, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = self.har_model(**inputs).logits
            probs = torch.softmax(logits, dim=1).squeeze(0)

        best_idx = int(torch.argmax(probs).item())
        top_label = self.har_model.config.id2label[best_idx]
        top_conf = float(probs[best_idx].item())
        
        return top_label, top_conf

    @staticmethod
    def _extract_motion_points(keypoints: np.ndarray) -> Optional[np.ndarray]:
        """Extract motion-rich keypoints from pose."""
        # COCO indices: 7-10 are upper body joints (hands and shoulders)
        idx = [7, 8, 9, 10]
        if keypoints is None or len(keypoints) <= max(idx):
            return None

        selected = keypoints[idx]
        
        # Handle both 2D (x,y) and 3D (x,y,conf) keypoints
        if selected.shape[1] >= 3:
            # If confidence available, filter by it
            valid = selected[:, 2] > 0.3
            if not np.any(valid):
                return None
            return selected[valid, :2]
        else:
            # If only (x,y), use all non-zero points
            valid = np.any(selected != 0, axis=1)
            if not np.any(valid):
                return None
            return selected[valid, :2]

    def pose_motion_analysis(self, curr_keypoints: Optional[np.ndarray], bbox_xyxy: np.ndarray) -> Dict:
        """
        Analyze motion from pose keypoints.
        Returns: {'motion': float, 'state': str, 'confidence': float}
        """
        if curr_keypoints is None:
            self.prev_pose_keypoints = None
            return {'motion': 0.0, 'state': 'ABSENT', 'confidence': 0.0}

        curr_points = self._extract_motion_points(curr_keypoints)
        prev_points = self._extract_motion_points(self.prev_pose_keypoints) if self.prev_pose_keypoints is not None else None

        self.prev_pose_keypoints = curr_keypoints.copy()

        if curr_points is None or prev_points is None:
            return {'motion': 0.0, 'state': 'ABSENT', 'confidence': 0.0}

        n = min(len(curr_points), len(prev_points))
        if n == 0:
            return {'motion': 0.0, 'state': 'ABSENT', 'confidence': 0.0}

        # Calculate motion magnitude
        deltas = np.linalg.norm(curr_points[:n] - prev_points[:n], axis=1)
        mean_delta = float(np.mean(deltas))

        w = float(max(1, bbox_xyxy[2] - bbox_xyxy[0]))
        h = float(max(1, bbox_xyxy[3] - bbox_xyxy[1]))
        diag = float(np.hypot(w, h))
        normalized_motion = mean_delta / max(diag, 1.0)

        # Determine state based on motion thresholds
        if normalized_motion >= self.motion_working:
            motion_state = "WORKING"
            confidence = min(normalized_motion / 0.1, 1.0)  # Scale to 0-1
        elif normalized_motion >= self.motion_idle:
            motion_state = "IDLE"
            confidence = 0.6
        else:
            motion_state = "IDLE"
            confidence = 0.4

        return {
            'motion': normalized_motion,
            'state': motion_state,
            'confidence': confidence
        }

    @staticmethod
    def map_action_to_state(action_label: str) -> str:
        """Map HAR action label to productivity state."""
        action_lower = action_label.lower().strip()
        
        if action_lower in WORKING_LABELS:
            return "WORKING"
        elif action_lower in IDLE_LABELS:
            return "IDLE"
        elif action_lower in ABSENT_LABELS:
            return "ABSENT"
        else:
            # DEFAULT: Treat unknown as IDLE (conservative)
            return "IDLE"

    def ensemble_state_determination(
        self,
        action_label: str,
        action_confidence: float,
        motion_result: Dict,
        bbox_xyxy: np.ndarray,
        current_time: float
    ) -> Tuple[str, float, str]:
        """
        NEW: Ensemble voting between HAR and motion-based detection.
        Returns: (state, confidence, reasoning)
        """
        
        # Map action to state
        har_state = self.map_action_to_state(action_label)
        motion_state = motion_result['state']
        motion_confidence = motion_result['confidence']
        
        reasoning = ""
        
        # LOGIC 1: If confidence is very low, use motion
        if action_confidence < self.conf_fallback_threshold:
            state = motion_state
            confidence = motion_confidence
            reasoning = f"LOW_HAR_CONF({action_confidence:.2f}→MOTION_FALLBACK)"
        
        # LOGIC 2: If confidence is good, use HAR with enhancement
        elif action_confidence >= self.conf_working_threshold:
            state = har_state
            confidence = action_confidence
            reasoning = f"HIGH_CONF_HAR({action_confidence:.2f})"
        
        # LOGIC 3: Medium confidence - use ensemble voting
        else:
            if har_state == motion_state:
                # Both agree - strong signal
                state = har_state
                confidence = (action_confidence + motion_confidence) / 2.0
                reasoning = f"ENSEMBLE_AGREE({confidence:.2f})"
            else:
                # Disagreement - weight by confidence
                if action_confidence > motion_confidence:
                    state = har_state
                    confidence = action_confidence
                    reasoning = f"HAR_HIGHER({action_confidence:.2f}vs{motion_confidence:.2f})"
                else:
                    state = motion_state
                    confidence = motion_confidence
                    reasoning = f"MOTION_HIGHER({motion_confidence:.2f}vs{action_confidence:.2f})"
        
        return state, confidence, reasoning

    def apply_temporal_smoothing(self, current_state: str, current_confidence: float) -> Tuple[str, float]:
        """
        NEW: Apply temporal consistency with weighted averaging.
        Recent frames weighted more heavily than older frames.
        """
        self.state_history.append(current_state)
        self.confidence_history.append(current_confidence)
        
        if len(self.state_history) < 3:
            return current_state, current_confidence
        
        # Weight recent frames more heavily
        history_list = list(self.state_history)
        weights = np.linspace(1.0, 2.0, len(history_list))  # Recent frames weighted 2x
        weights = weights / weights.sum()
        
        # Count states weighted by recency
        state_scores = {}
        for state, weight in zip(history_list, weights):
            state_scores[state] = state_scores.get(state, 0) + weight
        
        # Return most likely state
        smoothed_state = max(state_scores, key=state_scores.get)
        avg_confidence = np.mean(list(self.confidence_history))
        
        return smoothed_state, avg_confidence

    def validate_state_transition(self, prev_state: str, new_state: str) -> bool:
        """
        NEW: Validate state transition logic.
        Prevents unrealistic transitions like ABSENT→WORKING in 1 frame.
        """
        forbidden_transitions = {
            ('ABSENT', 'WORKING'): True,  # Can't go from absent to working immediately
            ('ABSENT', 'IDLE'): True,     # Should see person first
        }
        
        transition_key = (prev_state, new_state)
        if forbidden_transitions.get(transition_key, False):
            if self.verbose:
                print(f"[WARN] Invalid transition: {prev_state} → {new_state}, keeping {prev_state}")
            return False
        
        return True

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        current_time: float = None
    ) -> Tuple[np.ndarray, str, float, str]:
        """
        Process a single frame using improved logic.
        Returns: (annotated_frame, state, confidence, reasoning)
        """
        self.frame_count += 1
        if current_time is None:
            current_time = time.time()

        h, w = frame_bgr.shape[:2]

        # STEP 1: Person detection
        results = self.yolo(frame_bgr, conf=self.conf_thres, verbose=False)
        
        if len(results) == 0 or len(results[0].boxes) == 0:
            # No person detected
            self.absent_since = time.time()
            state = "ABSENT"
            confidence = 1.0
            reasoning = "NO_PERSON_DETECTED"
            annotated_frame = frame_bgr.copy()
            
            return annotated_frame, state, confidence, reasoning

        # STEP 2: Process first detection (main person)
        boxes = results[0].boxes.xyxy.cpu().numpy()
        keypoints = results[0].keypoints.xy.cpu().numpy() if results[0].keypoints else None
        
        # Take largest detection
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        largest_idx = np.argmax(areas)
        bbox_xyxy = boxes[largest_idx]
        bbox_keypoints = keypoints[largest_idx] if keypoints is not None else None

        # STEP 3: Check ROI (unless full frame)
        if self.roi.ready and not self._is_full_roi():
            if not self.roi.contains_bbox_center(bbox_xyxy):
                state = "IDLE"
                confidence = 0.8
                reasoning = "OUTSIDE_ROI"
                annotated_frame = frame_bgr.copy()
                return annotated_frame, state, confidence, reasoning

        # STEP 4: Get person crop for HAR
        x1, y1, x2, y2 = map(int, bbox_xyxy)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        
        if x2 - x1 < 10 or y2 - y1 < 10:
            state = "ABSENT"
            confidence = 0.5
            reasoning = "CROP_TOO_SMALL"
            return frame_bgr.copy(), state, confidence, reasoning

        crop_bgr = frame_bgr[y1:y2, x1:x2]

        # STEP 5: Action classification (HAR)
        action_label, action_confidence = self.classify_action(crop_bgr)

        # STEP 6: Motion analysis (fallback)
        motion_result = self.pose_motion_analysis(bbox_keypoints, bbox_xyxy)

        # STEP 7: Ensemble determination
        candidate_state, candidate_confidence, reasoning = self.ensemble_state_determination(
            action_label, action_confidence, motion_result, bbox_xyxy, current_time
        )

        # STEP 8: Temporal smoothing
        smoothed_state, smoothed_confidence = self.apply_temporal_smoothing(candidate_state, candidate_confidence)

        # STEP 9: Validate transition
        if not self.validate_state_transition(self.last_state, smoothed_state):
            smoothed_state = self.last_state
            reasoning += "|INVALID_TRANSITION_REJECTED"

        # STEP 10: Update state
        self.last_state = smoothed_state

        # STEP 11: Annotate frame
        annotated_frame = self._annotate_frame(
            frame_bgr.copy(), bbox_xyxy, action_label, action_confidence,
            smoothed_state, smoothed_confidence, reasoning
        )

        return annotated_frame, smoothed_state, smoothed_confidence, reasoning

    def _is_full_roi(self) -> bool:
        """Check if ROI covers full frame."""
        if not self.roi.ready:
            return True
        rx1, ry1, rx2, ry2 = self.roi.bounds()
        return rx1 <= 1 and ry1 <= 1 and rx2 >= 476 and ry2 >= 848

    def _annotate_frame(
        self, frame: np.ndarray, bbox: np.ndarray, action: str, action_conf: float,
        state: str, state_conf: float, reasoning: str
    ) -> np.ndarray:
        """Annotate frame with results."""
        x1, y1, x2, y2 = map(int, bbox)
        color = STATE_COLORS.get(state, (255, 255, 255))
        
        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Draw labels
        label_text = f"{state}({state_conf:.2f}) | {action}({action_conf:.2f})"
        cv2.putText(frame, label_text, (x1, y1 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Draw reasoning
        cv2.putText(frame, reasoning, (x1, y2 + 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        return frame

    def run(
        self,
        video_path: str,
        save_output: Optional[str] = None,
        logger: Optional[StateLogger] = None,
        show_window: bool = True,
        frame_step: int = 1,
    ) -> None:
        """
        Process video file frame-by-frame using improved logic.
        
        Args:
            video_path: Path to input video
            save_output: Optional path to save output video
            logger: Optional state logger for tracking
            show_window: Whether to display processing window
            frame_step: Process every Nth frame (1 = every frame)
        """
        if logger is not None:
            self.logger = logger

        self.reset_session_state()
        frame_step = max(1, int(frame_step))

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video: {video_path}")

        if show_window:
            cv2.namedWindow("Employee Monitor v2.0", cv2.WINDOW_NORMAL)
            cv2.setMouseCallback("Employee Monitor v2.0", self.mouse_callback)

        writer = None
        if save_output:
            out_path = Path(save_output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

        if show_window:
            print("🎬 v2.0 Monitor - Auto-ROI enabled (full frame). Draw with mouse to override. Press q to exit.")
        else:
            print(f"📽️  Headless mode. Processing every {frame_step} frame(s).")
            print(f"Input: {video_path}")
            if save_output:
                print(f"Output: {save_output}")

        frame_idx = 0
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_idx += 1
                if frame_idx % frame_step != 0:
                    continue

                # Process frame with v2.0 improvements
                annotated, state, confidence, reasoning = self.process_frame(frame)

                # Log if available
                if self.logger:
                    self.logger.log_state(state, self.frame_count)

                # Display if requested
                if show_window:
                    cv2.imshow("Employee Monitor v2.0", annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        print("User canceled")
                        break

                # Save if writer available
                if writer:
                    writer.write(annotated)

                # Print progress
                if frame_idx % 30 == 0:
                    print(f"  Frame {frame_idx} | State: {state} | Confidence: {confidence:.2f}")

        finally:
            cap.release()
            if writer:
                writer.release()
            if show_window:
                cv2.destroyAllWindows()

            print(f"\n✅ Processing complete!")
            print(f"  Total frames: {self.frame_count}")
            if save_output:
                print(f"  Video saved to: {save_output}")


# For backward compatibility
EmployeeMonitor = ImprovedEmployeeMonitor
