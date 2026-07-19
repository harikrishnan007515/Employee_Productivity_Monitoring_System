#!/usr/bin/env python3
"""
Working Hours Analysis Report Generator
Extracts: Working Hours, Non-Working Hours, Idle Time
"""

import json
from pathlib import Path
from datetime import timedelta

def generate_working_hours_report():
    """Generate working hours report from predictions."""
    
    # Load existing predictions
    with open('outputs/predictions.json', 'r') as f:
        predictions = json.load(f)
    
    print('\n' + '=' * 70)
    print('📊 WORKING HOURS ANALYSIS REPORT')
    print('=' * 70)
    
    # Video info
    print('\n📹 VIDEO DETAILS:')
    print(f'   File: {predictions.get("video_name", "dlcv_test_video1.mp4")}')
    print(f'   Duration: {predictions.get("total_duration_seconds", "9.93")}s')
    print(f'   Total Frames: {predictions.get("total_frames", 298)}')
    print(f'   FPS: {predictions.get("fps", 30)}')
    
    # Extract from session data
    session = predictions.get('session', {})
    working_frames = session.get('working_frames', 0)
    idle_frames = session.get('non_working_frames', 0)
    absent_frames = session.get('absent_frames', 0)
    total = working_frames + idle_frames + absent_frames
    
    # Convert to time (assuming 30fps)
    fps = 30
    working_seconds = working_frames / fps
    idle_seconds = idle_frames / fps
    absent_seconds = absent_frames / fps
    
    working_time = str(timedelta(seconds=int(working_seconds)))
    idle_time = str(timedelta(seconds=int(idle_seconds)))
    absent_time = str(timedelta(seconds=int(absent_seconds)))
    
    working_pct = (working_frames / total * 100) if total > 0 else 0
    idle_pct = (idle_frames / total * 100) if total > 0 else 0
    absent_pct = (absent_frames / total * 100) if total > 0 else 0
    
    # Confidence
    avg_conf = predictions.get('avg_confidence', 0)
    low_conf_pct = predictions.get('low_confidence_frames_pct', 34.9)
    
    # Display results
    print('\n✅ WORKING HOURS:')
    print(f'   Time: {working_time}')
    print(f'   Frames: {working_frames}')
    print(f'   Percentage: {working_pct:.1f}%')
    
    print('\n🚫 IDLE TIME (Non-Working):')
    print(f'   Time: {idle_time}')
    print(f'   Frames: {idle_frames}')
    print(f'   Percentage: {idle_pct:.1f}%')
    
    print('\n❓ ABSENT TIME (No Person):')
    print(f'   Time: {absent_time}')
    print(f'   Frames: {absent_frames}')
    print(f'   Percentage: {absent_pct:.1f}%')
    
    print('\n📈 CONFIDENCE METRICS:')
    print(f'   Average Confidence: {avg_conf*100:.1f}%')
    print(f'   Low-Confidence Frames: {low_conf_pct:.1f}%')
    
    # Additional analysis
    print('\n🎯 PRODUCTIVITY ANALYSIS:')
    if working_pct > 50:
        status = '✅ HIGHLY PRODUCTIVE'
    elif working_pct > 25:
        status = '⚠️  MODERATELY PRODUCTIVE'
    else:
        status = '❌ LOW PRODUCTIVITY'
    
    print(f'   Status: {status}')
    print(f'   Working: {working_pct:.1f}%')
    print(f'   Idle: {idle_pct:.1f}%')
    print(f'   Absent: {absent_pct:.1f}%')
    
    # Recommendations
    print('\n💡 INSIGHTS & RECOMMENDATIONS:')
    if working_pct < 20:
        print('   • Very low working time detected')
        print('   • Check if ROI needs adjustment')
        print('   • Verify camera positioning')
    elif idle_pct > 50:
        print('   • High idle time - consider motivational strategies')
        print('   • Review work assignments')
    else:
        print('   • Good work activity levels detected')
        print('   • Consider periodic breaks for health')
    
    if low_conf_pct > 30:
        print('   • High model uncertainty (>30% low-confidence frames)')
        print('   • v2.0 improvements should reduce this')
    
    print('\n' + '=' * 70)
    
    # Save to file
    report_data = {
        'video': predictions.get('video_name', 'dlcv_test_video1.mp4'),
        'working_hours': {
            'time': working_time,
            'frames': working_frames,
            'percentage': round(working_pct, 2)
        },
        'idle_time': {
            'time': idle_time,
            'frames': idle_frames,
            'percentage': round(idle_pct, 2)
        },
        'absent_time': {
            'time': absent_time,
            'frames': absent_frames,
            'percentage': round(absent_pct, 2)
        },
        'metrics': {
            'average_confidence': round(avg_conf, 4),
            'low_confidence_percentage': round(low_conf_pct, 2)
        }
    }
    
    with open('outputs/working_hours_report.json', 'w') as f:
        json.dump(report_data, f, indent=2)
    
    print(f'\n💾 Report saved to: outputs/working_hours_report.json')
    return report_data


if __name__ == '__main__':
    generate_working_hours_report()
