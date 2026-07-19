from __future__ import annotations

import sys
import threading
import time
import base64
import inspect
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import get_default_config
from monitor import EmployeeMonitor
from utils import StateLogger, get_video_info


class AnalyzeRequest(BaseModel):
    video_path: str = Field(..., description="Path to input video")
    output_json_path: str = Field("outputs/predictions.json", description="Path for JSON output")
    output_csv_path: Optional[str] = Field(None, description="Optional CSV output path")
    output_video_path: Optional[str] = Field(None, description="Optional annotated video output path")
    device: str = Field("cpu", description="cpu or cuda")
    yolo_conf: float = Field(0.5, ge=0.05, le=0.95)
    absent_timeout: float = Field(30.0, ge=1.0, le=600.0)
    frame_step: int = Field(2, ge=1, le=30, description="Process every Nth frame")
    headless: bool = Field(True, description="Disable UI window for faster processing")
    roi_x1: Optional[int] = Field(None, ge=0)
    roi_y1: Optional[int] = Field(None, ge=0)
    roi_x2: Optional[int] = Field(None, ge=0)
    roi_y2: Optional[int] = Field(None, ge=0)


class AnalyzeVideoRequest(BaseModel):
    video_path: str = Field(..., description="Path to uploaded video")
    device: str = Field("cuda", description="cpu or cuda")
    yolo_conf: float = Field(0.5, ge=0.05, le=0.95)
    absent_timeout: float = Field(30.0, ge=1.0, le=600.0)
    frame_step: int = Field(4, ge=1, le=30)
    headless: bool = Field(True)
    roi_x1: Optional[int] = Field(None, ge=0)
    roi_y1: Optional[int] = Field(None, ge=0)
    roi_x2: Optional[int] = Field(None, ge=0)
    roi_y2: Optional[int] = Field(None, ge=0)


class VideoFrameRequest(BaseModel):
    video_path: str = Field(..., description="Path to uploaded video")


class MonitorEngine:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._monitor: Optional[EmployeeMonitor] = None
        self._monitor_key: Optional[Tuple[str, float, float]] = None

    def _build_monitor(self, device: str, yolo_conf: float, absent_timeout: float) -> EmployeeMonitor:
        config = get_default_config()
        config.model.device = device
        config.model.conf_threshold = yolo_conf
        config.state_detection.absent_timeout_sec = absent_timeout

        return EmployeeMonitor(
            yolo_weights=config.model.yolo_weights,
            har_model_name=config.model.har_model_name,
            conf_thres=config.model.conf_threshold,
            absent_timeout_sec=config.state_detection.absent_timeout_sec,
            motion_threshold=config.state_detection.motion_threshold,
            smooth_window=config.state_detection.state_smooth_window,
            device=config.model.device,
            logger=None,
        )

    def _get_monitor(self, device: str, yolo_conf: float, absent_timeout: float) -> EmployeeMonitor:
        key = (device.strip().lower(), float(yolo_conf), float(absent_timeout))
        if self._monitor is None or self._monitor_key != key:
            self._monitor = self._build_monitor(
                device=key[0],
                yolo_conf=key[1],
                absent_timeout=key[2],
            )
            self._monitor_key = key
        return self._monitor

    def analyze(self, request: AnalyzeRequest) -> dict:
        with self._lock:
            video_path = _resolve_path(request.video_path)
            if not video_path.exists():
                raise HTTPException(status_code=404, detail=f"Video not found: {video_path}")

            output_json_path = _resolve_path(request.output_json_path)
            output_csv_path = _resolve_path(request.output_csv_path) if request.output_csv_path else None
            output_video_path = _resolve_path(request.output_video_path) if request.output_video_path else None

            monitor = self._get_monitor(
                device=request.device,
                yolo_conf=request.yolo_conf,
                absent_timeout=request.absent_timeout,
            )

            logger = StateLogger(
                output_csv_path=str(output_csv_path) if output_csv_path else None,
                output_json_path=str(output_json_path),
            )

            video_info = get_video_info(str(video_path))
            started = time.perf_counter()

            run_kwargs = {
                "video_path": str(video_path),
                "save_output": str(output_video_path) if output_video_path else None,
                "logger": logger,
                "show_window": not request.headless,
                "frame_step": request.frame_step,
            }

            fixed_roi = (
                int(request.roi_x1),
                int(request.roi_y1),
                int(request.roi_x2),
                int(request.roi_y2),
            ) if None not in (request.roi_x1, request.roi_y1, request.roi_x2, request.roi_y2) else None

            run_signature = inspect.signature(monitor.run)
            if fixed_roi is not None and "fixed_roi" in run_signature.parameters:
                run_kwargs["fixed_roi"] = fixed_roi

            monitor.run(**run_kwargs)

            roi_bounds = monitor.roi.bounds() if monitor.roi.ready else None
            logger.save(video_info=video_info, roi_bounds=roi_bounds)
            stats = logger.get_statistics()

            elapsed = time.perf_counter() - started
            fps_eff = float(stats.get("total_frames", 0)) / elapsed if elapsed > 0 else 0.0

            return {
                "status": "ok",
                "video_path": str(video_path),
                "output_json_path": str(output_json_path),
                "output_csv_path": str(output_csv_path) if output_csv_path else None,
                "output_video_path": str(output_video_path) if output_video_path else None,
                "frame_step": request.frame_step,
                "headless": request.headless,
                "processing_seconds": round(elapsed, 3),
                "effective_fps": round(fps_eff, 2),
                "stats": stats,
            }


def _resolve_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


app = FastAPI(
    title="Employee Productivity Monitoring Backend",
    description="Fast backend server for CV-based productivity inference",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = MonitorEngine()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/analyze")
def analyze(request: AnalyzeRequest) -> dict:
    return engine.analyze(request)


@app.post("/api/upload-video")
async def upload_video(file: UploadFile = File(...)) -> dict:
    content_type = file.content_type or ""
    if not content_type.startswith("video/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be a video")

    upload_dir = PROJECT_ROOT / "assets" / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    safe_name = Path(file.filename or "uploaded_video.mp4").name
    target_name = f"{int(time.time())}_{safe_name}"
    target_path = upload_dir / target_name

    with target_path.open("wb") as out:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)

    relative_path = target_path.relative_to(PROJECT_ROOT).as_posix()
    return {
        "video_id": relative_path,
        "message": "Video uploaded successfully",
    }


@app.post("/api/analyze-video")
def analyze_video(request: AnalyzeVideoRequest) -> dict:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    effective_device = request.device
    if effective_device.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            effective_device = "cpu"

    analysis_request = AnalyzeRequest(
        video_path=request.video_path,
        output_json_path=f"outputs/predictions_{timestamp}.json",
        output_csv_path=f"outputs/state_log_{timestamp}.csv",
        output_video_path=None,
        device=effective_device,
        yolo_conf=request.yolo_conf,
        absent_timeout=request.absent_timeout,
        frame_step=request.frame_step,
        headless=request.headless,
        roi_x1=request.roi_x1,
        roi_y1=request.roi_y1,
        roi_x2=request.roi_x2,
        roi_y2=request.roi_y2,
    )

    engine.analyze(analysis_request)

    # The monitor writes records through its logger during engine.analyze, so we read
    # the latest persisted JSON for frontend-friendly response shaping.
    output_json_path = _resolve_path(analysis_request.output_json_path)
    if not output_json_path.exists():
        raise HTTPException(status_code=500, detail="Analysis output not found")

    import json

    with output_json_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    frames = payload.get("frames", [])
    results = []
    confidences = []
    states = []
    for frame in frames:
        confidence = float(frame.get("action_confidence", 0.0) or 0.0)
        state = str(frame.get("model_state", "IDLE") or "IDLE")
        states.append(state)
        confidences.append(confidence)
        results.append(
            {
                "frame_id": int(frame.get("frame_idx", 0)),
                "state": state,
                "confidence": confidence,
                "action": str(frame.get("action_label", "unknown") or "unknown"),
                "timestamp": int(float(frame.get("timestamp_sec", 0.0)) * 1000),
                "reason": str(frame.get("info", "") or ""),
            }
        )

    transitions = 0
    for i in range(1, len(states)):
        if states[i] != states[i - 1]:
            transitions += 1

    summary_data = payload.get("session", {})
    avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
    low_conf = sum(1 for c in confidences if c < 0.4)

    return {
        "status": "success",
        "video_file": request.video_path,
        "frames_processed": int(summary_data.get("total_frames", len(results))),
        "results": results,
        "summary": {
            "working_time": int(summary_data.get("working_frames", 0)),
            "idle_time": int(summary_data.get("non_working_frames", 0)),
            "absent_time": int(summary_data.get("absent_frames", 0)),
            "avg_confidence": float(avg_conf),
            "low_conf_frames": int(low_conf),
            "anomalies": int(transitions),
        },
    }


@app.post("/api/video-first-frame")
def video_first_frame(request: VideoFrameRequest) -> dict:
    video_path = _resolve_path(request.video_path)
    if not video_path.exists():
        raise HTTPException(status_code=404, detail=f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail="Unable to open video")

    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise HTTPException(status_code=400, detail="Unable to read first frame")

    success, encoded = cv2.imencode(".jpg", frame)
    if not success:
        raise HTTPException(status_code=500, detail="Unable to encode frame")

    frame_b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
    return {
        "video_path": request.video_path,
        "width": int(frame.shape[1]),
        "height": int(frame.shape[0]),
        "image_base64": frame_b64,
        "mime_type": "image/jpeg",
    }
