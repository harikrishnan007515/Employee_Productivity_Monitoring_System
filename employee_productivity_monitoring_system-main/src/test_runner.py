"""
High-level test runner for Employee Productivity Monitor.
Provides easy interface with default configurations.
"""

from pathlib import Path
from typing import Optional

from monitor import EmployeeMonitor
from utils import StateLogger, get_video_info
from config import get_default_config


def run_monitor_session(
    video_path: str,
    output_video_path: Optional[str] = None,
    output_csv_path: Optional[str] = None,
    output_json_path: Optional[str] = None,
    device: str = "cuda",
    yolo_conf: float = 0.5,
    absent_timeout: float = 30.0,
    headless: bool = False,
    frame_step: int = 1,
) -> None:
    """
    Run a complete monitoring session on a video file.
    
    Args:
        video_path: Input video file path
        output_video_path: Optional output video with annotations
        output_csv_path: Optional CSV file to log state history
        output_json_path: Optional JSON file for structured frame/session output
        device: 'cuda' or 'cpu'
        yolo_conf: YOLO confidence threshold
        absent_timeout: Seconds of no-person before ABSENT state
        headless: Disable UI window for faster processing
        frame_step: Process every Nth frame (N>=1) for speed
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    
    # Get video info
    info = get_video_info(str(video_path))
    print(f"\n📹 Video Info:")
    print(f"   Resolution: {info['width']}x{info['height']}")
    print(f"   FPS: {info['fps']}")
    print(f"   Frames: {info['frame_count']}")
    print(f"   Duration: {info['duration_sec']:.1f}s\n")
    
    # Initialize monitor
    config = get_default_config()
    config.model.device = device
    config.model.conf_threshold = yolo_conf
    config.state_detection.absent_timeout_sec = absent_timeout
    
    # Initialize logger if requested (before monitor)
    logger = None
    if output_csv_path or output_json_path:
        logger = StateLogger(output_csv_path=output_csv_path, output_json_path=output_json_path)
    
    monitor = EmployeeMonitor(
        yolo_weights=config.model.yolo_weights,
        har_model_name=config.model.har_model_name,
        conf_thres=config.model.conf_threshold,
        absent_timeout_sec=config.state_detection.absent_timeout_sec,
        motion_threshold=config.state_detection.motion_threshold,
        smooth_window=config.state_detection.state_smooth_window,
        device=config.model.device,
        logger=logger,
    )
    
    # Run monitoring
    print("🎯 Starting employee monitoring session...")
    if headless:
        print(f"   Headless mode enabled (frame_step={max(1, frame_step)}).\n")
    else:
        print("   Auto-ROI uses full frame. Draw ROI with mouse to override, press Q to exit.\n")
    
    monitor.run(
        video_path=str(video_path),
        save_output=output_video_path,
        logger=logger,
        show_window=not headless,
        frame_step=frame_step,
    )
    
    # Save results
    if logger:
        roi_bounds = monitor.roi.bounds() if monitor.roi.ready else None
        logger.save(video_info=info, roi_bounds=roi_bounds)
        stats = logger.get_statistics()
        print(f"\n📊 Session Statistics:")
        print(f"   Working: {stats['working_frames']} frames ({stats['working_pct']:.1f}%)")
        print(f"   Idle: {stats['idle_frames']} frames ({stats['idle_pct']:.1f}%)")
        print(f"   Absent: {stats['absent_frames']} frames ({stats['absent_pct']:.1f}%)")
        if output_csv_path:
            print(f"   CSV log saved to: {output_csv_path}")
        if output_json_path:
            print(f"   JSON log saved to: {output_json_path}")
        print()
    
    if output_video_path:
        print(f"📹 Annotated video saved to: {output_video_path}\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run Employee Monitor with defaults")
    parser.add_argument("--video", type=str, required=True, help="Input video path")
    parser.add_argument("--output-video", type=str, default="", help="Output video path")
    parser.add_argument("--output-csv", type=str, default="", help="Output CSV log path")
    parser.add_argument("--output-json", type=str, default="", help="Output JSON log path")
    parser.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
    parser.add_argument("--conf", type=float, default=0.5, help="YOLO confidence")
    parser.add_argument("--timeout", type=float, default=30.0, help="Absent timeout seconds")
    parser.add_argument("--headless", action="store_true", help="Run without display window for faster processing")
    parser.add_argument("--frame-step", type=int, default=1, help="Process every Nth frame (>=1) for speed")
    
    args = parser.parse_args()
    
    run_monitor_session(
        video_path=args.video,
        output_video_path=args.output_video or None,
        output_csv_path=args.output_csv or None,
        output_json_path=args.output_json or None,
        device=args.device,
        yolo_conf=args.conf,
        absent_timeout=args.timeout,
        headless=args.headless,
        frame_step=max(1, args.frame_step),
    )
