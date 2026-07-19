"""
Quick-start helper script for Employee Productivity Monitoring System.
Provides an interactive setup and test wizard.
"""

import sys
from pathlib import Path
from typing import Optional


def print_header(title: str) -> None:
    """Print a formatted header."""
    print("\n" + "=" * 70)
    print(f"  {title}".center(70))
    print("=" * 70 + "\n")


def check_dependencies() -> bool:
    """Check if all required packages are installed."""
    print("Checking dependencies...")
    
    packages = [
        ("numpy", "numpy"),
        ("cv2", "opencv-python"),
        ("PIL", "pillow"),
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("ultralytics", "ultralytics"),
    ]
    
    missing = []
    for import_name, package_name in packages:
        try:
            __import__(import_name)
            print(f"  ✓ {package_name}")
        except ImportError:
            print(f"  ✗ {package_name} (MISSING)")
            missing.append(package_name)
    
    if missing:
        print(f"\n⚠️  Missing packages: {', '.join(missing)}")
        print("\nTo install, run:")
        print(f"  pip install {' '.join(missing)}\n")
        return False
    
    print("\n✓ All dependencies installed!\n")
    return True


def show_help() -> None:
    """Show help menu."""
    print_header("QUICK START GUIDE")
    
    print("""
1. SETUP
   ------
   Install dependencies:
   $ pip install -r requirements.txt

2. PREPARE TEST VIDEO
   -----------
   Place your test video in the assets/ folder:
   assets/test_video.mp4

3. RUN MONITOR
   -----------
   Option A - Basic run:
   $ python src/test_runner.py --video assets/test_video.mp4

   Option B - With output logging:
   $ python src/test_runner.py \\
       --video assets/test_video.mp4 \\
       --output-video outputs/result.mp4 \\
       --output-csv outputs/log.csv

   Option C - Advanced parameters:
   $ python src/monitor.py \\
       --video assets/test_video.mp4 \\
       --conf 0.6 \\
       --absent-timeout 60 \\
       --device cuda

4. ANALYZE RESULTS
   ----------------
   $ python src/analysis.py --csv outputs/log.csv

5. ROI SETUP (During execution)
   ----------------------------
   - Click and drag to draw the work zone ROI
   - Release mouse to confirm
   - Press 'Q' to start monitoring or exit

ADDITIONAL COMMANDS
===================

Get help on core monitor:
  $ python src/monitor.py --help

Compare multiple sessions:
  $ python src/analysis.py --csv session1.csv
  $ python src/analysis.py --csv session2.csv

Use CPU instead of GPU:
  $ python src/monitor.py --video input.mp4 --device cpu

Enable custom action labels (edit config.py):
  - WORKING_LABELS: Add/remove actions for "working" state
  - IDLE_LABELS: Add/remove actions for "idle" state
    """)


def test_video_loading() -> None:
    """Test if video can be loaded."""
    import cv2
    
    assets_dir = Path("../../assets")
    videos = list(assets_dir.glob("*.mp4")) + list(assets_dir.glob("*.avi"))
    
    if not videos:
        print("ℹ️  No test videos found in assets/ folder")
        print("   Place a video file (*.mp4 or *.avi) in assets/ to test\n")
        return
    
    print(f"Found {len(videos)} test video(s):")
    for vid in videos[:3]:
        cap = cv2.VideoCapture(str(vid))
        if cap.isOpened():
            fps = cap.get(cv2.CAP_PROP_FPS)
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            print(f"  ✓ {vid.name} ({frames} frames, {fps:.1f} FPS)")
            cap.release()
        else:
            print(f"  ✗ {vid.name} (cannot read)")


def main() -> None:
    """Run the setup wizard."""
    print_header("EMPLOYEE PRODUCTIVITY MONITORING - SETUP WIZARD")
    
    print("Welcome! This wizard will help you get started.\n")
    print("Select an option:")
    print("  1) Check dependencies")
    print("  2) Show quick-start guide")
    print("  3) Test video loading")
    print("  4) Show this menu")
    print("  5) Exit")
    print()
    
    while True:
        try:
            choice = input("Enter choice (1-5): ").strip()
            
            if choice == "1":
                if check_dependencies():
                    print("\n✓ You're ready to run the monitor!")
                    print("\nNext steps:")
                    print("  1. Add a test video to assets/")
                    print("  2. Run: python src/test_runner.py --video assets/your_video.mp4")
                    print("  3. Draw ROI on the video window")
                    print("  4. Press Q to start monitoring")
                
            elif choice == "2":
                show_help()
            
            elif choice == "3":
                print_header("TESTING VIDEO LOADING")
                test_video_loading()
            
            elif choice == "4":
                print("\nSelect an option:")
                print("  1) Check dependencies")
                print("  2) Show quick-start guide")
                print("  3) Test video loading")
                print("  4) Show this menu")
                print("  5) Exit")
                print()
            
            elif choice == "5":
                print("\n✓ Setup wizard complete!")
                print("Happy monitoring!\n")
                sys.exit(0)
            
            else:
                print("Invalid choice. Please enter 1-5.\n")
        
        except KeyboardInterrupt:
            print("\n\nSetup cancelled.")
            sys.exit(0)
        except Exception as e:
            print(f"Error: {e}\n")


if __name__ == "__main__":
    main()
