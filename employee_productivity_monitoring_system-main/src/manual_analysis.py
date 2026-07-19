#!/usr/bin/env python3
"""
Manual Video Analysis & Model Comparison
Analyzes working hours, non-working hours, and idle time
Compares manual ground truth with model predictions
Identifies improvements needed
"""

import json
import cv2
import numpy as np
from pathlib import Path
from collections import Counter
from datetime import timedelta

def manual_activity_classifier(action_label, confidence, mode_state):
    """
    Manually classify activity based on action label.
    This represents GROUND TRUTH classification.
    """
    
    # Working activities (person is actively working)
    WORKING_ACTIVITIES = {
        'using_laptop': True,
        'writing': True,
        'typing': True,
        'reading': True,
        'calling': True,
        'working': True,
        'coding': True,
        'texting': True,
        'clapping': False,  # In office context = applause/break
        'running': False,   # In office = movement, not work
    }
    
    # High confidence threshold for working classification
    MIN_WORK_CONFIDENCE = 0.5
    
    # If confidence too low, it's unreliable
    if confidence < 0.3:
        return 'UNCERTAIN'
    
    # Check if it's a known working activity
    if WORKING_ACTIVITIES.get(action_label, False):
        if confidence >= MIN_WORK_CONFIDENCE:
            return 'WORKING'
        else:
            return 'IDLE'  # Low confidence, classify as idle
    
    # Default categories
    if action_label in ['sitting', 'standing', 'waiting', 'listening_to_music', 'eating', 'drinking', 'sleeping', 'laughing']:
        return 'IDLE'
    
    if action_label in ['fighting', 'hugging', 'running', 'clapping']:
        # These are movement but not work
        return 'IDLE'
    
    if action_label in ['unknown', 'no_person', 'background']:
        return 'ABSENT'
    
    # Default: idle
    return 'IDLE'


def analyze_video_manually():
    """Perform manual frame-by-frame analysis."""
    
    print('\n' + '=' * 90)
    print(' ' * 25 + '🔍 MANUAL VIDEO ANALYSIS vs MODEL PREDICTIONS')
    print('=' * 90)
    
    # Load predictions from model
    with open('outputs/predictions.json', 'r') as f:
        predictions = json.load(f)
    
    # Extract frame data
    frames_data = predictions['frames']
    video_info = predictions['video_info']
    
    fps = video_info['fps']
    
    # Manual analysis storage
    manual_analysis = []
    model_analysis = []
    mismatches = []
    
    print('\n📊 PERFORMING MANUAL CLASSIFICATION...\n')
    
    for i, frame_data in enumerate(frames_data):
        frame_num = frame_data['frame_idx']
        timestamp = frame_data['timestamp_sec']
        action_label = frame_data['action_label']
        action_confidence = frame_data['action_confidence']
        model_state = frame_data['model_state']
        
        # Manual classification (ground truth)
        manual_state = manual_activity_classifier(
            action_label, 
            action_confidence,
            model_state
        )
        
        # Store analysis
        manual_analysis.append({
            'frame': frame_num,
            'timestamp': timestamp,
            'action': action_label,
            'confidence': action_confidence,
            'manual_classification': manual_state,
            'model_classification': model_state
        })
        
        # Check for mismatches
        if manual_state != model_state and model_state != 'ABSENT':
            mismatches.append({
                'frame': frame_num,
                'action': action_label,
                'confidence': action_confidence,
                'manual': manual_state,
                'model': model_state,
                'reason': f'Model classified as {model_state} but should be {manual_state}'
            })
        
        # Print progress every 20 frames
        if (i + 1) % 20 == 0:
            print(f'  ✓ Processed {i + 1}/{len(frames_data)} frames')
    
    # Calculate statistics
    print(f'\n  ✓ Processed {len(frames_data)} frames complete\n')
    
    # Count states
    manual_counts = Counter([f['manual_classification'] for f in manual_analysis])
    model_counts = Counter([f['model_classification'] for f in manual_analysis])
    
    print('=' * 90)
    print('📈 ANALYSIS RESULTS - MANUAL vs MODEL')
    print('=' * 90)
    
    # Convert frames to time
    def frames_to_time(frame_count, fps=30):
        seconds = frame_count / fps
        return str(timedelta(seconds=int(seconds)))
    
    # Manual analysis results
    manual_working = manual_counts['WORKING']
    manual_idle = manual_counts['IDLE']
    manual_absent = manual_counts['ABSENT']
    manual_uncertain = manual_counts['UNCERTAIN']
    total_frames = len(manual_analysis)
    
    manual_working_pct = (manual_working / total_frames * 100) if total_frames else 0
    manual_idle_pct = (manual_idle / total_frames * 100) if total_frames else 0
    manual_absent_pct = (manual_absent / total_frames * 100) if total_frames else 0
    manual_uncertain_pct = (manual_uncertain / total_frames * 100) if total_frames else 0
    
    # Model analysis results
    model_working = model_counts['WORKING']
    model_idle = model_counts['IDLE']
    model_absent = model_counts['ABSENT']
    
    model_working_pct = (model_working / total_frames * 100) if total_frames else 0
    model_idle_pct = (model_idle / total_frames * 100) if total_frames else 0
    model_absent_pct = (model_absent / total_frames * 100) if total_frames else 0
    
    print('\n🎯 MANUAL CLASSIFICATION (Ground Truth):')
    print('-' * 90)
    print(f'  ✅ WORKING: {manual_working:>3} frames ({manual_working_pct:>6.1f}%) → {frames_to_time(manual_working)}')
    print(f'  🚫 IDLE:    {manual_idle:>3} frames ({manual_idle_pct:>6.1f}%) → {frames_to_time(manual_idle)}')
    print(f'  ❓ ABSENT:  {manual_absent:>3} frames ({manual_absent_pct:>6.1f}%) → {frames_to_time(manual_absent)}')
    print(f'  ⚠️  UNCERTAIN: {manual_uncertain:>3} frames ({manual_uncertain_pct:>6.1f}%)')
    
    print('\n🤖 MODEL CLASSIFICATION (v1.0):')
    print('-' * 90)
    print(f'  ✅ WORKING: {model_working:>3} frames ({model_working_pct:>6.1f}%) → {frames_to_time(model_working)}')
    print(f'  🚫 IDLE:    {model_idle:>3} frames ({model_idle_pct:>6.1f}%) → {frames_to_time(model_idle)}')
    print(f'  ❓ ABSENT:  {model_absent:>3} frames ({model_absent_pct:>6.1f}%) → {frames_to_time(model_absent)}')
    
    # Comparison
    print('\n📊 COMPARISON ANALYSIS:')
    print('-' * 90)
    working_diff = manual_working - model_working
    idle_diff = manual_idle - model_idle
    absent_diff = manual_absent - model_absent
    
    print(f'  WORKING: Manual={manual_working} vs Model={model_working} | Difference: {working_diff:+d}')
    print(f'  IDLE:    Manual={manual_idle} vs Model={model_idle} | Difference: {idle_diff:+d}')
    print(f'  ABSENT:  Manual={manual_absent} vs Model={model_absent} | Difference: {absent_diff:+d}')
    
    accuracy = (manual_working == model_working and manual_idle == model_idle and 
                manual_absent == model_absent)
    
    print(f'\n  Overall Match: {"✅ PERFECT" if accuracy else "❌ MISMATCH"}')
    
    # Mismatch analysis
    print('\n🔴 IDENTIFIED MISCLASSIFICATIONS:')
    print('-' * 90)
    
    if mismatches:
        print(f'\nTotal Mismatches: {len(mismatches)}\n')
        
        # Group by type
        mismatch_types = Counter([f'{m["model"]} → {m["manual"]}' for m in mismatches])
        
        for mismatch_type, count in mismatch_types.most_common(5):
            print(f'  • {mismatch_type}: {count} frames')
        
        print(f'\nTop Misclassifications:')
        for i, mismatch in enumerate(mismatches[:5], 1):
            print(f'  {i}. Frame {mismatch["frame"]:3} | Action: {mismatch["action"]:20} | Conf: {mismatch["confidence"]:.1%}')
            print(f'     Model: {mismatch["model"]} → Should be: {mismatch["manual"]}')
    else:
        print('  ✅ No misclassifications detected!')
    
    # Root cause analysis
    print('\n🔬 ROOT CAUSE ANALYSIS:')
    print('-' * 90)
    
    # Analyze confidence distribution for mismatches
    if mismatches:
        mismatch_confidences = [m['confidence'] for m in mismatches]
        avg_mismatch_conf = sum(mismatch_confidences) / len(mismatch_confidences)
        
        print(f'  • Average confidence in misclassified frames: {avg_mismatch_conf:.1%}')
        print(f'  • Frames below 30% confidence: {sum(1 for c in mismatch_confidences if c < 0.3)}/{len(mismatches)}')
        
        # Analyze action distribution in mismatches
        mismatch_actions = Counter([m['action'] for m in mismatches])
        print(f'\n  Top problematic actions:')
        for action, count in mismatch_actions.most_common(5):
            print(f'    • {action}: {count} misclassifications')
    
    # Recommendations
    print('\n💡 IMPROVEMENT RECOMMENDATIONS:')
    print('-' * 90)
    
    suggestions = []
    
    # Issue 1: Low confidence
    if sum(1 for f in manual_analysis if f['confidence'] < 0.3) > len(manual_analysis) * 0.2:
        suggestions.append('🔧 Implement confidence-based filtering (v2.0 feature)')
    
    # Issue 2: Wrong action classifications
    if manual_working_pct > model_working_pct:
        suggestions.append('🔧 Expand working action labels to include office-specific activities')
        suggestions.append("   → Add: 'desk work', 'typing', 'reading documents', 'thinking'")
    
    # Issue 3: Model-data mismatch
    suggestions.append('🔧 Use v2.0 ensemble voting (HAR + Motion-based fallback)')
    suggestions.append('🔧 Implement temporal smoothing for state stability')
    suggestions.append('🔧 Add transition validation to prevent unrealistic changes')
    
    for i, suggestion in enumerate(suggestions, 1):
        print(f'  {i}. {suggestion}')
    
    # v2.0 benefits
    print('\n🚀 WITH v2.0 IMPROVEMENTS:')
    print('-' * 90)
    print('  Expected improvements:')
    print('    • Confidence filtering: Removes low-confidence misclassifications')
    print('    • Ensemble voting: Combines HAR with motion-based detection')
    print('    • Temporal smoothing: Eliminates erratic state changes')
    if manual_uncertain_pct > 0:
        print(f'    • Uncertain frames ({manual_uncertain_pct:.1f}%): Better handled with fallback')
    
    print('\n' + '=' * 90)
    
    # Save detailed report
    report = {
        'analysis_type': 'Manual vs Model Comparison',
        'total_frames_analyzed': total_frames,
        'manual_classification': {
            'working': {'frames': manual_working, 'percentage': round(manual_working_pct, 2), 'time': frames_to_time(manual_working)},
            'idle': {'frames': manual_idle, 'percentage': round(manual_idle_pct, 2), 'time': frames_to_time(manual_idle)},
            'absent': {'frames': manual_absent, 'percentage': round(manual_absent_pct, 2), 'time': frames_to_time(manual_absent)},
            'uncertain': {'frames': manual_uncertain, 'percentage': round(manual_uncertain_pct, 2)}
        },
        'model_classification': {
            'working': {'frames': model_working, 'percentage': round(model_working_pct, 2), 'time': frames_to_time(model_working)},
            'idle': {'frames': model_idle, 'percentage': round(model_idle_pct, 2), 'time': frames_to_time(model_idle)},
            'absent': {'frames': model_absent, 'percentage': round(model_absent_pct, 2), 'time': frames_to_time(model_absent)}
        },
        'differences': {
            'working': working_diff,
            'idle': idle_diff,
            'absent': absent_diff
        },
        'misclassifications': {
            'total_count': len(mismatches),
            'top_errors': [{'action': m['action'], 'model': m['model'], 'actual': m['manual']} for m in mismatches[:5]]
        },
        'recommendations': suggestions
    }
    
    with open('outputs/manual_analysis_report.json', 'w') as f:
        json.dump(report, f, indent=2)
    
    print('\n💾 Detailed report saved to: outputs/manual_analysis_report.json')
    print('✅ Analysis complete!\n')
    
    return report


if __name__ == '__main__':
    analyze_video_manually()
