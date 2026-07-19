# Employee Productivity Monitoring System

Simple video-based employee activity monitoring with ROI (Region of Interest) selection for a single target person.

## What This Project Does

- Upload a video and select one target person on frame 1.
- Tracks that target person inside ROI through the video.
- Classifies each processed frame into:
  - `WORKING`
  - `IDLE`
  - `ABSENT`
- Generates a time report:
  - Total Time
  - Working Hours
  - Non-Working Hours
  - Idle Time

## Models Used

1. YOLO11m-pose (Ultralytics)
- Person detection and keypoints.

2. HAR model (SigLIP image classifier)
- Action prediction from cropped person image.
- Local model path: `models/HAR`

## How Prediction Works

For each processed frame:

1. Detect persons with YOLO.
2. Keep only the selected ROI target person.
3. Predict action using HAR model.
4. Convert action to state (`WORKING` / `IDLE`) using label mapping.
5. Use pose-motion fallback when HAR confidence is weak.
6. Apply temporal smoothing across recent frames.
7. Log frame state and confidence.

## Time Calculation

Let:
- `total_seconds` = total video duration
- `total_frames` = total processed frames
- `working_frames` = frames predicted as `WORKING`
- `idle_frames` = frames predicted as `IDLE`
- `absent_frames` = frames predicted as `ABSENT`

Then:

- `working_seconds = total_seconds * (working_frames / total_frames)`
- `idle_seconds = total_seconds * (idle_frames / total_frames)`
- `nonworking_seconds = total_seconds * ((idle_frames + absent_frames) / total_frames)`

## How To Start

## 1) Setup

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2) Start Backend

From project root:

```powershell
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

Or from `backend/`:

```powershell
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

## 3) Start Frontend

```powershell
cd frontend
npm install
npm run dev
```

## API Endpoints

- `GET /health`
- `POST /api/upload-video`
- `POST /api/video-first-frame`
- `POST /api/analyze-video`

## Typical Usage Flow

1. Upload video.
2. Get first frame.
3. Draw ROI on one person.
4. Run analysis.
5. View/download time report.
