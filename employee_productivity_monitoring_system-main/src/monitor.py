"""
Employee Productivity Monitoring System

Pipeline:
1) YOLO11m-pose: person detection + ROI presence
2) Local HAR model (./models/HAR): activity classification on person crop
3) Fallback: pose keypoint motion delta for WORKING vs IDLE

States:
- WORKING: Person in ROI and action/motion indicates working behavior
- IDLE: Person present but idle actions or outside ROI
- ABSENT: No person detected in frame for a sustained timeout
"""

from __future__ import annotations

import argparse
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, TYPE_CHECKING

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, SiglipForImageClassification
from ultralytics import YOLO

if TYPE_CHECKING:
    from utils import StateLogger


WORKING_LABELS = {
    "clapping",
    "using_laptop",
    "calling",
    "texting",
    "hugging",
    "running",
    "fighting",
}

IDLE_LABELS = {
    "sitting",
    "sleeping",
    "laughing",
    "listening_to_music",
    "drinking",
    "eating",
}

STATE_COLORS: Dict[str, Tuple[int, int, int]] = {
    "WORKING": (0, 220, 0),
    "IDLE": (0, 165, 255),
    "ABSENT": (0, 0, 255),
}

# Confidence-aware fusion thresholds for HAR + motion fallback.
HAR_STRONG_CONF = 0.45
HAR_WORKING_WEAK_CONF = 0.20
HAR_IDLE_OVERRIDE_CONF = 0.65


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


class EmployeeMonitor:
    def __init__(
        self,
        yolo_weights: str = "yolo11m-pose.pt",
        har_model_name: str = "./models/HAR",
        conf_thres: float = 0.5,
        absent_timeout_sec: float = 30.0,
        motion_threshold: float = 0.03,
        smooth_window: int = 12,
        device: Optional[str] = None,
        logger: Optional[StateLogger] = None,
    ) -> None:
        self.conf_thres = conf_thres
        self.absent_timeout_sec = absent_timeout_sec
        self.motion_threshold = motion_threshold
        self.logger = logger

        requested_device = (device or "").strip().lower()
        if not requested_device:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        elif requested_device.startswith("cuda") and not torch.cuda.is_available():
            print("[WARN] CUDA requested but not available in this PyTorch build. Falling back to CPU.")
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
        self.state_history = deque(maxlen=max(3, smooth_window))
        self.frame_count = 0
        self.fixed_roi_mode = False
        self.target_person_center: Optional[Tuple[float, float]] = None

    def reset_session_state(self) -> None:
        """Reset mutable per-video state for safe monitor reuse."""
        self.roi = ROIState()
        self.last_state = "ABSENT"
        self.absent_since = time.time()
        self.prev_pose_keypoints = None
        self.state_history.clear()
        self.frame_count = 0
        self.fixed_roi_mode = False
        self.target_person_center = None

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
        # COCO indices for upper body motion-rich joints.
        idx = [7, 8, 9, 10]  # left/right elbow + left/right wrist
        if keypoints is None or len(keypoints) <= max(idx):
            return None

        selected = keypoints[idx]  # shape [4, 3] => x, y, conf
        valid = selected[:, 2] > 0.3
        if not np.any(valid):
            return None

        return selected[valid, :2]

    def pose_motion_fallback(self, curr_keypoints: Optional[np.ndarray], bbox_xyxy: np.ndarray) -> Optional[str]:
        if curr_keypoints is None:
            self.prev_pose_keypoints = None
            return None

        curr_points = self._extract_motion_points(curr_keypoints)
        prev_points = self._extract_motion_points(self.prev_pose_keypoints) if self.prev_pose_keypoints is not None else None

        self.prev_pose_keypoints = curr_keypoints.copy()

        if curr_points is None or prev_points is None:
            return None

        n = min(len(curr_points), len(prev_points))
        if n == 0:
            return None

        deltas = np.linalg.norm(curr_points[:n] - prev_points[:n], axis=1)
        mean_delta = float(np.mean(deltas))

        w = float(max(1, bbox_xyxy[2] - bbox_xyxy[0]))
        h = float(max(1, bbox_xyxy[3] - bbox_xyxy[1]))
        diag = float(np.hypot(w, h))
        normalized_motion = mean_delta / max(diag, 1.0)

        return "WORKING" if normalized_motion >= self.motion_threshold else "IDLE"

    @staticmethod
    def map_action_to_state(action_label: str) -> str:
        if action_label in WORKING_LABELS:
            return "WORKING"
        if action_label in IDLE_LABELS:
            return "IDLE"
        return "IDLE"

    def smooth_state(self, state: str) -> str:
        self.state_history.append(state)
        votes = Counter(self.state_history)
        return votes.most_common(1)[0][0]

    def draw_hud(self, frame: np.ndarray, state: str, info_line: str) -> None:
        color = STATE_COLORS[state]
        h, w = frame.shape[:2]

        cv2.rectangle(frame, (0, 0), (w, 74), (0, 0, 0), -1)
        cv2.putText(
            frame,
            f"ZONE STATUS: {state}",
            (12, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            color,
            2,
        )
        cv2.putText(
            frame,
            info_line,
            (12, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (230, 230, 230),
            2,
        )

    def process_frame(self, frame: np.ndarray, fps: float = 25.0) -> Tuple[np.ndarray, str]:
        # If no ROI is drawn, default to full frame so processing can continue.
        if not self.roi.ready and not self.roi.drawing:
            h, w = frame.shape[:2]
            self.roi.x1, self.roi.y1 = 0, 0
            self.roi.x2, self.roi.y2 = max(0, w - 1), max(0, h - 1)
            self.roi.ready = True

        if self.roi.drawing or self.roi.ready:
            cv2.rectangle(
                frame,
                (self.roi.x1, self.roi.y1),
                (self.roi.x2, self.roi.y2),
                (255, 255, 0),
                2,
            )

        if not self.roi.ready:
            cv2.putText(
                frame,
                "Draw work-zone ROI, then release mouse",
                (12, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (0, 255, 255),
                2,
            )
            return frame, "ABSENT"

        result = self.yolo(frame, conf=self.conf_thres, verbose=False)[0]

        person_anywhere = False
        person_in_roi = False
        state = "ABSENT"
        info_line = "No person detected"
        detected_action_label = "unknown"
        detected_action_conf = 0.0

        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes.xyxy.cpu().numpy()
            cls_ids = result.boxes.cls.cpu().numpy().astype(int)
            confs = result.boxes.conf.cpu().numpy()

            keypoints = None
            if getattr(result, "keypoints", None) is not None and getattr(result.keypoints, "data", None) is not None:
                keypoints = result.keypoints.data.cpu().numpy()  # [N, 17, 3]

            person_candidates = []
            for i, bbox in enumerate(boxes):
                if cls_ids[i] != 0:
                    continue  # class 0 = person

                person_anywhere = True
                x1, y1, x2, y2 = bbox.astype(int)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (180, 180, 180), 1)

                cx = float(bbox[0] + bbox[2]) / 2.0
                cy = float(bbox[1] + bbox[3]) / 2.0
                in_roi = self.roi.contains_bbox_center(bbox)
                person_candidates.append(
                    {
                        "index": i,
                        "bbox": bbox,
                        "conf": float(confs[i]),
                        "center": (cx, cy),
                        "in_roi": in_roi,
                    }
                )

            selected = None
            roi_candidates = [c for c in person_candidates if c["in_roi"]]
            if self.fixed_roi_mode and roi_candidates:
                if self.target_person_center is None:
                    rx1, ry1, rx2, ry2 = self.roi.bounds()
                    roi_center = ((rx1 + rx2) / 2.0, (ry1 + ry2) / 2.0)
                    selected = min(
                        roi_candidates,
                        key=lambda c: (c["center"][0] - roi_center[0]) ** 2 + (c["center"][1] - roi_center[1]) ** 2,
                    )
                else:
                    target_cx, target_cy = self.target_person_center
                    selected = min(
                        roi_candidates,
                        key=lambda c: (c["center"][0] - target_cx) ** 2 + (c["center"][1] - target_cy) ** 2,
                    )
            elif roi_candidates:
                selected = roi_candidates[0]

            if selected is not None:
                i = int(selected["index"])
                bbox = selected["bbox"]
                person_in_roi = True
                self.absent_since = None
                self.target_person_center = selected["center"]

                x1, y1, x2, y2 = bbox.astype(int)
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(frame.shape[1], x2)
                y2 = min(frame.shape[0], y2)
                crop = frame[y1:y2, x1:x2]

                action_label = "unknown"
                action_conf = 0.0
                model_state = None

                if crop.size > 0:
                    try:
                        action_label, action_conf = self.classify_action(crop)
                        detected_action_label = action_label
                        detected_action_conf = action_conf
                        model_state = self.map_action_to_state(action_label)
                    except Exception:
                        model_state = None

                curr_kpts = keypoints[i] if keypoints is not None and i < len(keypoints) else None
                fallback_state = self.pose_motion_fallback(curr_kpts, bbox)

                if model_state is None and fallback_state is None:
                    state = "IDLE"
                    info_line = "Uncertain action, defaulting to IDLE"
                elif model_state is None:
                    state = fallback_state or "IDLE"
                    info_line = "Action model uncertain, using pose motion fallback"
                elif action_conf >= HAR_STRONG_CONF:
                    state = model_state
                    info_line = f"HAR strong: {action_label} ({action_conf:.0%})"
                elif fallback_state is not None:
                    if model_state == "WORKING" and action_conf >= HAR_WORKING_WEAK_CONF:
                        state = "WORKING"
                        info_line = f"HAR+motion working: {action_label} ({action_conf:.0%})"
                    elif model_state == "IDLE" and fallback_state == "WORKING" and action_conf < HAR_IDLE_OVERRIDE_CONF:
                        state = "WORKING"
                        info_line = f"Motion override to WORKING ({action_label} {action_conf:.0%})"
                    else:
                        state = fallback_state
                        info_line = f"Motion fallback: {fallback_state} ({action_label} {action_conf:.0%})"
                else:
                    if model_state == "WORKING" and action_conf >= HAR_WORKING_WEAK_CONF:
                        state = "WORKING"
                        info_line = f"HAR weak working accepted: {action_label} ({action_conf:.0%})"
                    else:
                        state = "IDLE"
                        info_line = f"HAR low confidence idle: {action_label} ({action_conf:.0%})"

                color = STATE_COLORS[state]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame,
                    f"TARGET PERSON {selected['conf']:.0%}",
                    (x1, max(16, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )
                cv2.putText(
                    frame,
                    f"ACT: {detected_action_label} {detected_action_conf:.0%}",
                    (x1, min(frame.shape[0] - 8, y2 + 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )

        if not person_in_roi:
            # In fixed ROI mode, only the selected person in ROI is considered.
            if person_anywhere and not self.fixed_roi_mode:
                state = "IDLE"
                info_line = "Person present but outside ROI"
                self.absent_since = None
                self.prev_pose_keypoints = None
            else:
                now = time.time()
                if self.absent_since is None:
                    self.absent_since = now
                if now - self.absent_since >= self.absent_timeout_sec:
                    state = "ABSENT"
                    info_line = "No person for timeout window"
                else:
                    state = self.last_state
                    remaining = max(0.0, self.absent_timeout_sec - (now - self.absent_since))
                    info_line = f"No person, waiting ABSENT timeout ({remaining:.1f}s)"
                self.prev_pose_keypoints = None

        state = self.smooth_state(state)
        self.last_state = state
        if detected_action_label != "unknown":
            info_line = f"{info_line} | Pred: {detected_action_label} ({detected_action_conf:.0%})"
        self.draw_hud(frame, state, info_line)
        
        # Log if logger is available
        if self.logger is not None:
            timestamp_sec = self.frame_count / fps if fps > 0 else 0.0
            self.logger.log_frame(
                frame_idx=self.frame_count,
                timestamp_sec=timestamp_sec,
                state=state,
                action_label=detected_action_label,
                action_confidence=detected_action_conf,
                info=info_line,
            )
        
        self.frame_count += 1
        return frame, state

    def run(
        self,
        video_path: str,
        save_output: Optional[str] = None,
        logger: Optional[StateLogger] = None,
        show_window: bool = True,
        frame_step: int = 1,
        fixed_roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> None:
        if logger is not None:
            self.logger = logger

        self.reset_session_state()

        if fixed_roi is not None:
            rx1, ry1, rx2, ry2 = fixed_roi
            self.roi.x1 = int(rx1)
            self.roi.y1 = int(ry1)
            self.roi.x2 = int(rx2)
            self.roi.y2 = int(ry2)
            self.roi.ready = True
            self.fixed_roi_mode = True

        frame_step = max(1, int(frame_step))

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video: {video_path}")

        if show_window:
            cv2.namedWindow("Employee Monitor", cv2.WINDOW_NORMAL)
            cv2.setMouseCallback("Employee Monitor", self.mouse_callback)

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
            print("Auto-ROI enabled (full frame). Draw with mouse to override. Press q to exit.")
        else:
            print(f"Headless mode enabled. Processing every {frame_step} frame(s).")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break

            if self.frame_count % frame_step != 0:
                self.frame_count += 1
                continue

            vis_frame, _ = self.process_frame(frame, fps=fps)
            if writer is not None:
                writer.write(vis_frame)

            if show_window:
                cv2.imshow("Employee Monitor", vis_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        cap.release()
        if writer is not None:
            writer.release()
        if show_window:
            cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Employee Productivity Monitoring System")
    parser.add_argument("--video", type=str, required=True, help="Path to input video file")
    parser.add_argument("--output", type=str, default="", help="Optional path to save output video")
    parser.add_argument("--yolo", type=str, default="yolo11m-pose.pt", help="YOLO pose weights")
    parser.add_argument(
        "--har-model",
        type=str,
        default="./models/HAR",
        help="HAR model ID or local model folder path",
    )
    parser.add_argument("--conf", type=float, default=0.5, help="YOLO confidence threshold")
    parser.add_argument(
        "--absent-timeout",
        type=float,
        default=30.0,
        help="Seconds with no person before ABSENT",
    )
    parser.add_argument(
        "--motion-threshold",
        type=float,
        default=0.03,
        help="Normalized keypoint motion threshold for fallback WORKING",
    )
    parser.add_argument("--device", type=str, default="", help="cpu or cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    monitor = EmployeeMonitor(
        yolo_weights=args.yolo,
        har_model_name=args.har_model,
        conf_thres=args.conf,
        absent_timeout_sec=args.absent_timeout,
        motion_threshold=args.motion_threshold,
        device=args.device or None,
    )
    monitor.run(video_path=args.video, save_output=args.output or None)


if __name__ == "__main__":
    main()
