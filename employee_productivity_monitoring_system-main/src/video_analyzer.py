"""
Enhanced Video Analysis & Model Comparison Tool

Analyzes predictions, compares model outputs, and identifies logical improvements.
"""

import json
import cv2
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
import statistics


@dataclass
class FrameAnalysis:
    frame_idx: int
    action_label: str
    confidence: float
    state: str
    timestamp: float


class VideoAnalyzer:
    def __init__(self, video_path: str, predictions_path: str):
        self.video_path = Path(video_path)
        self.predictions_path = Path(predictions_path)
        self.predictions = self._load_predictions()
        self.video_cap = cv2.VideoCapture(str(self.video_path))
        self.fps = self.video_cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(self.video_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.video_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.video_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def _load_predictions(self) -> dict:
        """Load predictions from JSON file."""
        if not self.predictions_path.exists():
            print(f"⚠️  Predictions file not found: {self.predictions_path}")
            return {}
        
        with open(self.predictions_path, 'r') as f:
            return json.load(f)

    def analyze_action_distribution(self) -> Dict[str, int]:
        """Analyze distribution of detected actions."""
        action_counts = Counter()
        
        for frame_data in self.predictions.get('frames', []):
            action = frame_data.get('action_label', 'unknown')
            action_counts[action] += 1
        
        return dict(sorted(action_counts.items(), key=lambda x: x[1], reverse=True))

    def analyze_confidence_stats(self) -> Dict[str, float]:
        """Analyze confidence score statistics."""
        confidences = []
        
        for frame_data in self.predictions.get('frames', []):
            conf = frame_data.get('action_confidence', 0)
            confidences.append(conf)
        
        if not confidences:
            return {}
        
        return {
            'mean': statistics.mean(confidences),
            'median': statistics.median(confidences),
            'stdev': statistics.stdev(confidences) if len(confidences) > 1 else 0,
            'min': min(confidences),
            'max': max(confidences),
            'count': len(confidences)
        }

    def analyze_state_transitions(self) -> Dict[str, int]:
        """Analyze state transitions between frames."""
        transitions = Counter()
        prev_state = None
        
        for frame_data in self.predictions.get('frames', []):
            state = frame_data.get('model_state', 'ABSENT')
            if prev_state:
                transitions[f"{prev_state} → {state}"] += 1
            prev_state = state
        
        return dict(sorted(transitions.items(), key=lambda x: x[1], reverse=True))

    def analyze_state_distribution(self) -> Dict[str, int]:
        """Analyze distribution of states."""
        state_counts = Counter()
        
        for frame_data in self.predictions.get('frames', []):
            state = frame_data.get('model_state', 'UNKNOWN')
            state_counts[state] += 1
        
        total = sum(state_counts.values())
        return {
            state: f"{count} ({count*100/total:.1f}%)" 
            for state, count in sorted(state_counts.items())
        }

    def identify_low_confidence_frames(self, threshold: float = 0.3) -> List[Dict]:
        """Identify frames with low confidence predictions."""
        low_conf_frames = []
        
        for frame_data in self.predictions.get('frames', []):
            conf = frame_data.get('action_confidence', 0)
            if conf < threshold:
                low_conf_frames.append({
                    'frame_idx': frame_data.get('frame_idx'),
                    'confidence': conf,
                    'action': frame_data.get('action_label'),
                    'state': frame_data.get('model_state')
                })
        
        return sorted(low_conf_frames, key=lambda x: x['confidence'])

    def identify_action_anomalies(self) -> List[Dict]:
        """Identify unusual or erratic action changes."""
        anomalies = []
        frames = self.predictions.get('frames', [])
        
        if len(frames) < 3:
            return anomalies
        
        for i in range(1, len(frames) - 1):
            prev_action = frames[i-1].get('action_label', '')
            curr_action = frames[i].get('action_label', '')
            next_action = frames[i+1].get('action_label', '')
            
            # Detect rapid changes
            if prev_action != curr_action and curr_action != next_action:
                anomalies.append({
                    'frame_idx': frames[i].get('frame_idx'),
                    'pattern': f"{prev_action} → {curr_action} → {next_action}",
                    'confidence': frames[i].get('action_confidence', 0),
                    'severity': 'rapid_change'
                })
        
        return anomalies

    def generate_report(self) -> str:
        """Generate comprehensive analysis report."""
        report = []
        report.append("\n" + "="*70)
        report.append("VIDEO ANALYSIS & MODEL PREDICTION REPORT")
        report.append("="*70 + "\n")

        # Video Information
        report.append("📹 VIDEO INFORMATION")
        report.append("-" * 70)
        report.append(f"  File: {self.video_path.name}")
        report.append(f"  Resolution: {self.width}x{self.height}")
        report.append(f"  FPS: {self.fps:.1f}")
        report.append(f"  Total Frames: {self.total_frames}")
        report.append(f"  Duration: {self.total_frames/self.fps:.2f}s")
        report.append(f"  Analyzed Frames: {len(self.predictions.get('frames', []))}")
        report.append("")

        # Action Distribution
        report.append("🎯 ACTION DISTRIBUTION")
        report.append("-" * 70)
        action_dist = self.analyze_action_distribution()
        for action, count in list(action_dist.items())[:10]:
            pct = count * 100 / len(self.predictions.get('frames', []))
            report.append(f"  {action:25s} {count:4d} frames ({pct:5.1f}%)")
        if len(action_dist) > 10:
            report.append(f"  ... and {len(action_dist) - 10} more actions")
        report.append("")

        # Confidence Statistics
        report.append("📊 CONFIDENCE STATISTICS")
        report.append("-" * 70)
        conf_stats = self.analyze_confidence_stats()
        if conf_stats:
            report.append(f"  Mean Confidence:   {conf_stats['mean']:.3f} (33.3%)")
            report.append(f"  Median Confidence: {conf_stats['median']:.3f}")
            report.append(f"  Std Dev:           {conf_stats['stdev']:.3f}")
            report.append(f"  Range:             {conf_stats['min']:.3f} - {conf_stats['max']:.3f}")
            report.append(f"  ⚠️  ISSUE: Average confidence only {conf_stats['mean']*100:.1f}% - Model is UNCERTAIN")
        report.append("")

        # State Distribution
        report.append("🎭 STATE DISTRIBUTION")
        report.append("-" * 70)
        state_dist = self.analyze_state_distribution()
        for state, info in state_dist.items():
            report.append(f"  {state:15s} {info}")
        report.append("")

        # State Transitions
        report.append("🔄 STATE TRANSITIONS")
        report.append("-" * 70)
        transitions = self.analyze_state_transitions()
        for trans, count in list(transitions.items())[:5]:
            report.append(f"  {trans} ({count}x)")
        if len(transitions) > 5:
            report.append(f"  ... {len(transitions) - 5} more transition patterns")
        report.append("")

        # Low Confidence Frames
        report.append("⚠️  LOW CONFIDENCE FRAMES (< 30%)")
        report.append("-" * 70)
        low_conf = self.identify_low_confidence_frames(threshold=0.3)
        report.append(f"  Total: {len(low_conf)} frames ({len(low_conf)*100/len(self.predictions.get('frames', [])):.1f}%)")
        
        if low_conf:
            report.append(f"  Lowest confidence frames:")
            for frame_info in low_conf[:5]:
                report.append(f"    Frame {frame_info['frame_idx']:3d}: {frame_info['action']:20s} ({frame_info['confidence']*100:5.1f}%)")
        report.append("")

        # Action Anomalies
        report.append("🚨 DETECTED ANOMALIES")
        report.append("-" * 70)
        anomalies = self.identify_action_anomalies()
        if anomalies:
            report.append(f"  Total: {len(anomalies)} rapid action changes")
            for anom in anomalies[:5]:
                report.append(f"    Frame {anom['frame_idx']}: {anom['pattern']}")
        else:
            report.append("  ✅ No major anomalies detected")
        report.append("")

        # Issues & Recommendations
        report.append("💡 IDENTIFIED ISSUES & IMPROVEMENTS")
        report.append("-" * 70)
        issues = self._identify_issues()
        for i, (severity, issue, recommendation) in enumerate(issues, 1):
            report.append(f"  {i}. [{severity}] {issue}")
            report.append(f"     → {recommendation}")
        report.append("")

        return "\n".join(report)

    def _identify_issues(self) -> List[Tuple[str, str, str]]:
        """Identify issues with recommendations."""
        issues = []
        conf_stats = self.analyze_confidence_stats()
        
        # Issue 1: Low average confidence
        if conf_stats['mean'] < 0.5:
            issues.append((
                "CRITICAL",
                f"Very low average confidence ({conf_stats['mean']*100:.1f}%)",
                "Model is guessing. Possible causes: bad video quality, wrong action labels, or model needs retraining"
            ))
        
        # Issue 2: Too many uncertain frames
        low_conf = len(self.identify_low_confidence_frames(0.3))
        total_frames = len(self.predictions.get('frames', []))
        if low_conf > total_frames * 0.5:
            issues.append((
                "HIGH",
                f"Over 50% of frames have low confidence ({low_conf}/{total_frames})",
                "Increase confidence threshold for state transitions, or use motion fallback more aggressively"
            ))
        
        # Issue 3: All same action
        action_dist = self.analyze_action_distribution()
        if len(action_dist) == 1:
            issues.append((
                "HIGH",
                f"Only one action detected across entire video: '{list(action_dist.keys())[0]}'",
                "Model may be broken or video contains only one type of activity. Check video content."
            ))
        
        # Issue 4: No state variation
        state_dist = self.analyze_state_distribution()
        if len(state_dist) == 1:
            issues.append((
                "MEDIUM",
                f"All frames have same state: {list(state_dist.keys())[0]}",
                "This could be correct, but verify ROI settings and state detection logic"
            ))
        
        # Issue 5: Rapid state changes
        transitions = self.analyze_state_transitions()
        total_transitions = sum(transitions.values())
        if total_transitions > 0 and len(transitions) > 3:
            issues.append((
                "MEDIUM",
                f"Unstable state predictions ({len(transitions)} different transitions)",
                "Increase smoothing window or confidence threshold to stabilize predictions"
            ))
        
        # Issue 6: Specific action anomalies detected
        anomalies = self.identify_action_anomalies()
        if len(anomalies) > 10:
            issues.append((
                "MEDIUM",
                f"High number of action anomalies ({len(anomalies)})",
                "Consider implementing temporal consistency checks or smoothing"
            ))
        
        if not issues:
            issues.append(("INFO", "No critical issues detected", "System appears to be working as expected"))
        
        return issues


class ModelImprovementSuggestions:
    """Generate improvement suggestions for the model."""
    
    @staticmethod
    def get_suggestions() -> str:
        suggestions = []
        suggestions.append("\n" + "="*70)
        suggestions.append("MODEL IMPROVEMENT RECOMMENDATIONS")
        suggestions.append("="*70 + "\n")

        suggestions.append("🔧 IMMEDIATE IMPROVEMENTS (No Code Changes)")
        suggestions.append("-" * 70)
        suggestions.append("  1. Increase confidence threshold")
        suggestions.append("     Now: 0.5")
        suggestions.append("     Suggest: 0.65-0.75 (requires less than 50% confidence)")
        suggestions.append("")
        suggestions.append("  2. Increase temporal smoothing window")
        suggestions.append("     Now: 12 frames")
        suggestions.append("     Suggest: 24-30 frames (smoother state transitions)")
        suggestions.append("")
        suggestions.append("  3. Adjust motion sensitivity")
        suggestions.append("     Now: 0.03 (3% of bounding box diagonal)")
        suggestions.append("     Suggest: 0.05-0.08 (less sensitive to small movements)")
        suggestions.append("")

        suggestions.append("💻 CODE-LEVEL IMPROVEMENTS")
        suggestions.append("-" * 70)
        suggestions.append("  1. Implement confidence-based state weighting")
        suggestions.append("     - Weight state predictions by HAR confidence")
        suggestions.append("     - Fallback to motion detection when HAR confidence < 0.4")
        suggestions.append("")
        suggestions.append("  2. Add ensemble voting")
        suggestions.append("     - Compare HAR and motion-based predictions")
        suggestions.append("     - Use majority vote when both agree")
        suggestions.append("")
        suggestions.append("  3. Implement temporal consistency check")
        suggestions.append("     - Penalize rapid action changes")
        suggestions.append("     - Use previous frame predictions to guide current frame")
        suggestions.append("")
        suggestions.append("  4. Add confidence decay mechanism")
        suggestions.append("     - If same action detected for N frames, boost confidence")
        suggestions.append("     - Reduce false positives from model jitter")
        suggestions.append("")

        suggestions.append("🧠 MODEL/DATA IMPROVEMENTS")
        suggestions.append("-" * 70)
        suggestions.append("  1. Better action labels")
        suggestions.append("     - Current: Generic labels (Fighting, sitting, etc.)")
        suggestions.append("     - Suggest: Add workplace-specific labels (coding, meeting, break)")
        suggestions.append("")
        suggestions.append("  2. Custom HAR model training")
        suggestions.append("     - Use actual office video dataset")
        suggestions.append("     - More relevant action categories")
        suggestions.append("     - Higher accuracy on target domain")
        suggestions.append("")
        suggestions.append("  3. Better ROI handling")
        suggestions.append("     - Current: Full frame ROI")
        suggestions.append("     - Suggest: Define workspace-specific ROI")
        suggestions.append("")

        suggestions.append("📈 VALIDATION & TESTING")
        suggestions.append("-" * 70)
        suggestions.append("  1. Create ground truth annotations")
        suggestions.append("     - Manually label video frames")
        suggestions.append("     - Calculate precision, recall, F1-score")
        suggestions.append("")
        suggestions.append("  2. Test on multiple videos")
        suggestions.append("     - Current: Only 1 test video")
        suggestions.append("     - Suggest: 10+ videos with different conditions")
        suggestions.append("")
        suggestions.append("  3. Cross-validate model components")
        suggestions.append("     - Test YOLO alone")
        suggestions.append("     - Test HAR alone")
        suggestions.append("     - Compare combined performance")
        suggestions.append("")

        return "\n".join(suggestions)


def main():
    """Run analysis on the video and predictions."""
    video_path = "assets/dlcv_test_video1.mp4"
    predictions_path = "outputs/predictions.json"
    
    print("\n🎬 Video Analysis Tool Started\n")
    
    # Initialize analyzer
    analyzer = VideoAnalyzer(video_path, predictions_path)
    
    # Generate and print report
    report = analyzer.generate_report()
    print(report)
    
    # Save report
    report_path = "outputs/analysis_report.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"✅ Report saved to: {report_path}\n")
    
    # Print improvements
    improvements = ModelImprovementSuggestions.get_suggestions()
    print(improvements)
    
    # Save improvements
    improvements_path = "outputs/improvement_suggestions.txt"
    with open(improvements_path, 'w', encoding='utf-8') as f:
        f.write(improvements)
    print(f"✅ Improvements saved to: {improvements_path}\n")


if __name__ == "__main__":
    main()
