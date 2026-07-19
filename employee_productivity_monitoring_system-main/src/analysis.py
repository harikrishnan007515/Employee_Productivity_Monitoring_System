"""
Analysis module for employee monitoring statistics and insights.
"""

from pathlib import Path
from typing import Dict, List, Any
import csv
from datetime import datetime, timedelta

import cv2
import numpy as np


class MonitoringAnalyzer:
    """Analyze logged monitoring data to compute statistics and insights."""
    
    def __init__(self, csv_log_path: str) -> None:
        self.csv_path = Path(csv_log_path)
        self.records: List[Dict[str, Any]] = []
        self.load_records()
    
    def load_records(self) -> None:
        """Load records from CSV file."""
        with open(self.csv_path, "r") as f:
            reader = csv.DictReader(f)
            self.records = list(reader)
    
    def get_summary_stats(self) -> Dict[str, Any]:
        """Get overall statistics."""
        if not self.records:
            return {}
        
        total = len(self.records)
        working = sum(1 for r in self.records if r["state"] == "WORKING")
        idle = sum(1 for r in self.records if r["state"] == "IDLE")
        absent = sum(1 for r in self.records if r["state"] == "ABSENT")
        
        return {
            "total_frames": total,
            "working_frames": working,
            "working_pct": 100.0 * working / total if total > 0 else 0,
            "idle_frames": idle,
            "idle_pct": 100.0 * idle / total if total > 0 else 0,
            "absent_frames": absent,
            "absent_pct": 100.0 * absent / total if total > 0 else 0,
        }
    
    def get_state_transitions(self) -> List[Dict[str, Any]]:
        """Detect and return state transition points."""
        transitions = []
        if len(self.records) < 2:
            return transitions
        
        prev_state = None
        for i, record in enumerate(self.records):
            curr_state = record["state"]
            if prev_state is not None and prev_state != curr_state:
                transitions.append({
                    "frame": i,
                    "timestamp": float(record["timestamp_sec"]),
                    "from_state": prev_state,
                    "to_state": curr_state,
                })
            prev_state = curr_state
        
        return transitions
    
    def get_state_durations(self) -> Dict[str, List[float]]:
        """Get duration of each continuous state segment in seconds."""
        durations = {"WORKING": [], "IDLE": [], "ABSENT": []}
        
        if len(self.records) < 2:
            return durations
        
        current_state = None
        start_time = 0.0
        
        for record in self.records:
            state = record["state"]
            timestamp = float(record["timestamp_sec"])
            
            if state != current_state:
                if current_state is not None:
                    duration = timestamp - start_time
                    durations[current_state].append(duration)
                current_state = state
                start_time = timestamp
        
        # Handle last segment
        if current_state is not None and self.records:
            last_time = float(self.records[-1]["timestamp_sec"])
            duration = last_time - start_time
            if duration > 0:
                durations[current_state].append(duration)
        
        return durations
    
    def get_avg_segment_duration(self) -> Dict[str, float]:
        """Get average duration of each state segment."""
        durations = self.get_state_durations()
        avg_durations = {}
        
        for state, times in durations.items():
            if times:
                avg_durations[state] = sum(times) / len(times)
            else:
                avg_durations[state] = 0.0
        
        return avg_durations
    
    def print_report(self) -> None:
        """Print comprehensive analysis report."""
        stats = self.get_summary_stats()
        transitions = self.get_state_transitions()
        avg_segments = self.get_avg_segment_duration()
        
        print("\n" + "="*70)
        print("EMPLOYEE MONITORING ANALYSIS REPORT".center(70))
        print("="*70)
        
        print("\n📊 OVERALL STATISTICS:")
        print(f"  Total Frames: {stats['total_frames']}")
        print(f"  Duration: {float(self.records[-1]['timestamp_sec']) - float(self.records[0]['timestamp_sec']):.1f}s" 
              if self.records else "N/A")
        print(f"\n  WORKING: {stats['working_frames']} frames ({stats['working_pct']:.1f}%)")
        print(f"  IDLE:    {stats['idle_frames']} frames ({stats['idle_pct']:.1f}%)")
        print(f"  ABSENT:  {stats['absent_frames']} frames ({stats['absent_pct']:.1f}%)")
        
        print(f"\n⏱️  AVERAGE SEGMENT DURATIONS:")
        for state, dur in avg_segments.items():
            if dur > 0:
                print(f"  {state}: {dur:.2f}s")
        
        print(f"\n🔄 STATE TRANSITIONS: {len(transitions)} detected")
        if transitions:
            print("\n  Top 5 transitions:")
            for trans in transitions[:5]:
                print(f"    Frame {trans['frame']:5d} ({trans['timestamp']:6.2f}s): "
                      f"{trans['from_state']:8s} → {trans['to_state']:8s}")
        
        print("\n" + "="*70 + "\n")


def compare_sessions(csv_paths: List[str]) -> None:
    """Compare multiple monitoring sessions."""
    analyzers = [MonitoringAnalyzer(path) for path in csv_paths]
    
    print("\n" + "="*70)
    print("MULTI-SESSION COMPARISON".center(70))
    print("="*70)
    
    for i, analyzer in enumerate(analyzers):
        stats = analyzer.get_summary_stats()
        print(f"\nSession {i+1}: {analyzer.csv_path.name}")
        print(f"  Working: {stats['working_pct']:.1f}%")
        print(f"  Idle:    {stats['idle_pct']:.1f}%")
        print(f"  Absent:  {stats['absent_pct']:.1f}%")
    
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Analyze monitoring results")
    parser.add_argument("--csv", type=str, required=True, help="Input CSV log file")
    args = parser.parse_args()
    
    analyzer = MonitoringAnalyzer(args.csv)
    analyzer.print_report()
