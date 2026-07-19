#!/usr/bin/env python3
"""
Interactive Video Analyzer with ROI Selection & Working Hours Report
Collects: Working Hours, Non-Working Hours, Idle Time
"""

import json
from pathlib import Path
from collections import defaultdict, Counter
from datetime import timedelta
import numpy as np

from config_improved import get_balanced_config
from monitor_improved import ImprovedEmployeeMonitor


def convert_frames_to_time(frame_count, fps=30.0):
    """Convert frame count to HH:MM:SS format."""
    seconds = frame_count / fps
    return str(timedelta(seconds=int(seconds)))


def analyze_video_with_roi(
    video_path: str,
    verbose: bool = True,
    show_window: bool = True
):
    """
    Analyze video and generate working hours report.
    
    Args:
        video_path: Path to video file
        verbose: Print detailed progress
        show_window: Show interactive window for ROI selection
    
    Returns:
        dict with analysis results
    """
    
    print("\n" + "=" * 70)
    print("🎬 INTERACTIVE VIDEO ANALYZER - WORKING HOURS REPORT")
    print("=" * 70)
    
    if show_window:
        print("\n📍 ROI SELECTION:")
        print("  1. Draw a rectangle with your MOUSE to define Region of Interest")
        print("  2. Click and drag to select the workspace area")
        print("  3. Press 'q' when done defining ROI")
        print("  4. Processing will begin automatically")
        print()
        input("Press ENTER when ready to start ROI selection...")
    
    # Initialize improved monitor
    config = get_balanced_config()
    monitor = ImprovedEmployeeMonitor(
        yolo_weights="models/yolo11m-pose.pt",
        har_model_name="models/HAR",
        conf_thres=config.model.conf_threshold,
        smooth_window=config.state_detection.state_smooth_window,
        verbose=False
    )
    
    # Get video properties
    import cv2
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    
    total_duration = convert_frames_to_time(total_frames, fps)
    
    print(f"\n📹 VIDEO INFO:")
    print(f"  File: {Path(video_path).name}")
    print(f"  Total Frames: {total_frames}")
    print(f"  Duration: {total_duration}")
    print(f"  FPS: {fps}")
    print()
    
    # Process video with ROI if show_window is enabled
    if show_window:
        print("Processing video with ROI selection...")
        temp_output = "outputs/temp_roi_video.mp4"
        monitor.run(
            video_path,
            save_output=temp_output,
            show_window=True
        )
        print(f"\n✅ ROI selection complete!")
        print(f"  ROI selected: {monitor.roi.bounds() if monitor.roi.ready else 'Full frame'}")
    
    # Now collect frame-by-frame data
    print("\n🔄 COLLECTING FRAME DATA...")
    cap = cv2.VideoCapture(video_path)
    
    state_timeline = []  # [(frame_num, state, confidence, action)]
    state_counts = Counter()
    frame_num = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_num += 1
        annotated, state, confidence, reasoning = monitor.process_frame(frame)
        state_timeline.append({
            'frame': frame_num,
            'time': convert_frames_to_time(frame_num, fps),
            'state': state,
            'confidence': float(confidence),
            'reasoning': reasoning
        })
        state_counts[state] += 1
        
        if frame_num % 30 == 0:
            print(f"  {frame_num}/{total_frames} frames processed...")
    
    cap.release()
    
    # Calculate statistics
    print("\n📊 ANALYZING RESULTS...")
    
    total_frames_analyzed = len(state_timeline)
    
    # Count states
    working_frames = state_counts.get('WORKING', 0)
    idle_frames = state_counts.get('IDLE', 0)
    absent_frames = state_counts.get('ABSENT', 0)
    
    # Convert to time
    working_time = convert_frames_to_time(working_frames, fps)
    idle_time = convert_frames_to_time(idle_frames, fps)
    absent_time = convert_frames_to_time(absent_frames, fps)
    
    # Calculate percentages
    working_pct = (working_frames / total_frames_analyzed * 100) if total_frames_analyzed > 0 else 0
    idle_pct = (idle_frames / total_frames_analyzed * 100) if total_frames_analyzed > 0 else 0
    absent_pct = (absent_frames / total_frames_analyzed * 100) if total_frames_analyzed > 0 else 0
    
    # Average confidence
    confidences = [f['confidence'] for f in state_timeline]
    avg_confidence = np.mean(confidences) if confidences else 0
    
    results = {
        'video_file': Path(video_path).name,
        'total_duration': total_duration,
        'total_frames': total_frames_analyzed,
        'fps': fps,
        'roi_used': monitor.roi.ready,
        'roi_coordinates': monitor.roi.bounds() if monitor.roi.ready else None,
        'working_hours': {
            'frames': working_frames,
            'time': working_time,
            'percentage': round(working_pct, 2)
        },
        'idle_time': {
            'frames': idle_frames,
            'time': idle_time,
            'percentage': round(idle_pct, 2)
        },
        'absent_time': {
            'frames': absent_frames,
            'time': absent_time,
            'percentage': round(absent_pct, 2)
        },
        'average_confidence': round(avg_confidence, 4),
        'state_timeline': state_timeline
    }
    
    return results


def generate_report(results):
    """Generate summary report."""
    
    print("\n" + "=" * 70)
    print("📋 ANALYSIS REPORT - WORKING HOURS BREAKDOWN")
    print("=" * 70)
    
    print(f"\n📹 VIDEO DETAILS:")
    print(f"  File: {results['video_file']}")
    print(f"  Duration: {results['total_duration']}")
    print(f"  Total Frames: {results['total_frames']}")
    print(f"  Average Confidence: {results['average_confidence']:.2%}")
    
    if results['roi_used']:
        coords = results['roi_coordinates']
        print(f"  ROI Used: YES")
        print(f"    Bounds: ({coords[0]}, {coords[1]}) to ({coords[2]}, {coords[3]})")
    else:
        print(f"  ROI Used: NO (full frame)")
    
    print(f"\n✅ WORKING HOURS:")
    print(f"  ├─ Time: {results['working_hours']['time']}")
    print(f"  ├─ Frames: {results['working_hours']['frames']}")
    print(f"  └─ Percentage: {results['working_hours']['percentage']}%")
    
    print(f"\n🚫 NON-WORKING (IDLE) TIME:")
    print(f"  ├─ Time: {results['idle_time']['time']}")
    print(f"  ├─ Frames: {results['idle_time']['frames']}")
    print(f"  └─ Percentage: {results['idle_time']['percentage']}%")
    
    print(f"\n❓ ABSENT TIME (No person detected):")
    print(f"  ├─ Time: {results['absent_time']['time']}")
    print(f"  ├─ Frames: {results['absent_time']['frames']}")
    print(f"  └─ Percentage: {results['absent_time']['percentage']}%")
    
    # Summary
    total_work_percent = results['working_hours']['percentage']
    total_idle_percent = results['idle_time']['percentage']
    
    print(f"\n📈 SUMMARY:")
    print(f"  Working: {total_work_percent:.1f}%")
    print(f"  Idle: {total_idle_percent:.1f}%")
    print(f"  Absent: {results['absent_time']['percentage']:.1f}%")
    
    if total_work_percent > 50:
        print(f"  ✅ Status: PRODUCTIVE")
    elif total_work_percent > 25:
        print(f"  ⚠️  Status: MODERATE")
    else:
        print(f"  ⚠️  Status: LOW ACTIVITY")
    
    print("\n" + "=" * 70)
    return results


if __name__ == "__main__":
    import sys
    
    video_path = "assets/dlcv_test_video1.mp4"
    
    # Run analysis
    results = analyze_video_with_roi(
        video_path,
        verbose=True,
        show_window=True
    )
    
    # Display report
    generate_report(results)
    
    # Save results as JSON
    output_file = "outputs/working_hours_report.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n💾 Report saved: {output_file}")
