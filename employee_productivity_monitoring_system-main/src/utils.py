"""
Utility functions for video handling, ROI management, and data serialization.
"""

from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import json
import csv
from datetime import datetime

import cv2
import numpy as np


def get_video_info(video_path: str) -> Dict[str, Any]:
    """Extract video metadata (fps, width, height, frame_count)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = frame_count / fps if fps > 0 else 0
    
    cap.release()
    
    return {
        "fps": fps,
        "width": width,
        "height": height,
        "frame_count": frame_count,
        "duration_sec": duration_sec,
    }


def create_video_writer(video_path: str, output_path: str) -> Tuple[cv2.VideoWriter, Dict[str, Any]]:
    """Create a VideoWriter object for output video."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    cap.release()
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    
    return writer, {"fps": fps, "width": width, "height": height}


def save_roi_to_file(roi_bounds: Tuple[int, int, int, int], output_path: str) -> None:
    """Save ROI bounds to JSON file for reuse."""
    x1, y1, x2, y2 = roi_bounds
    data = {
        "x1": int(x1),
        "y1": int(y1),
        "x2": int(x2),
        "y2": int(y2),
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)


def load_roi_from_file(roi_path: str) -> Tuple[int, int, int, int]:
    """Load ROI bounds from JSON file."""
    with open(roi_path, "r") as f:
        data = json.load(f)
    return (data["x1"], data["y1"], data["x2"], data["y2"])


class StateLogger:
    """Log frame-level state transitions and statistics."""
    
    def __init__(self, output_csv_path: Optional[str] = None, output_json_path: Optional[str] = None) -> None:
        self.output_csv_path = Path(output_csv_path) if output_csv_path else None
        self.output_json_path = Path(output_json_path) if output_json_path else None
        if self.output_csv_path is not None:
            self.output_csv_path.parent.mkdir(parents=True, exist_ok=True)
        if self.output_json_path is not None:
            self.output_json_path.parent.mkdir(parents=True, exist_ok=True)
        self.records: List[Dict[str, Any]] = []
        self.start_time = datetime.now()

    @staticmethod
    def _to_productivity_state(model_state: str) -> str:
        if model_state == "WORKING":
            return "working"
        if model_state == "ABSENT":
            return "absent"
        return "non_working"
    
    def log_frame(
        self,
        frame_idx: int,
        timestamp_sec: float,
        state: str,
        action_label: str = "",
        action_confidence: float = 0.0,
        info: str = "",
    ) -> None:
        """Log a single frame's state."""
        record = {
            "frame_idx": frame_idx,
            "timestamp_sec": timestamp_sec,
            "state": state,
            "action_label": action_label,
            "action_confidence": action_confidence,
            "info": info,
        }
        self.records.append(record)
    
    def save(self, video_info: Optional[Dict[str, Any]] = None, roi_bounds: Optional[Tuple[int, int, int, int]] = None) -> None:
        """Write records to configured CSV/JSON outputs."""
        if not self.records:
            return

        if self.output_csv_path is not None:
            with open(self.output_csv_path, "w", newline="") as f:
                fieldnames = list(self.records[0].keys())
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(self.records)

        if self.output_json_path is not None:
            self._save_json(video_info=video_info, roi_bounds=roi_bounds)

    def _save_json(self, video_info: Optional[Dict[str, Any]] = None, roi_bounds: Optional[Tuple[int, int, int, int]] = None) -> None:
        """Write a structured JSON file for backend consumption."""
        stats = self.get_statistics()

        frame_predictions: List[Dict[str, Any]] = []
        for record in self.records:
            frame_predictions.append(
                {
                    "frame_idx": int(record["frame_idx"]),
                    "timestamp_sec": float(record["timestamp_sec"]),
                    "model_state": str(record["state"]),
                    "productivity_state": self._to_productivity_state(str(record["state"])),
                    "action_label": str(record.get("action_label", "")),
                    "action_confidence": float(record.get("action_confidence", 0.0)),
                    "info": str(record.get("info", "")),
                }
            )

        roi_json: Optional[Dict[str, int]] = None
        if roi_bounds is not None:
            x1, y1, x2, y2 = roi_bounds
            roi_json = {
                "x1": int(x1),
                "y1": int(y1),
                "x2": int(x2),
                "y2": int(y2),
            }

        payload: Dict[str, Any] = {
            "project": "employee_productivity_monitoring_system",
            "generated_at": datetime.now().isoformat(),
            "session": {
                "total_frames": int(stats.get("total_frames", 0)),
                "working_frames": int(stats.get("working_frames", 0)),
                "non_working_frames": int(stats.get("idle_frames", 0)),
                "absent_frames": int(stats.get("absent_frames", 0)),
                "working_pct": float(stats.get("working_pct", 0.0)),
                "non_working_pct": float(stats.get("idle_pct", 0.0)),
                "absent_pct": float(stats.get("absent_pct", 0.0)),
            },
            "video_info": video_info or {},
            "roi": roi_json,
            "frames": frame_predictions,
        }

        assert self.output_json_path is not None
        with open(self.output_json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Compute state statistics."""
        if not self.records:
            return {}
        
        states = [r["state"] for r in self.records]
        total_frames = len(states)
        
        working_count = states.count("WORKING")
        idle_count = states.count("IDLE")
        absent_count = states.count("ABSENT")
        
        return {
            "total_frames": total_frames,
            "working_frames": working_count,
            "working_pct": (working_count / total_frames * 100) if total_frames > 0 else 0,
            "idle_frames": idle_count,
            "idle_pct": (idle_count / total_frames * 100) if total_frames > 0 else 0,
            "absent_frames": absent_count,
            "absent_pct": (absent_count / total_frames * 100) if total_frames > 0 else 0,
        }


def draw_roi_guide(frame: np.ndarray) -> None:
    """Draw on-screen instructions for ROI drawing."""
    h, w = frame.shape[:2]
    cv2.putText(
        frame,
        "INSTRUCTIONS: Click and drag to define work zone ROI",
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        "Release mouse to confirm ROI. Press Q to start monitoring.",
        (20, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2,
    )
