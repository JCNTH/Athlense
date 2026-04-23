# Athlense — API Specification

**Backend:** FastAPI (Python 3.11) on `localhost:8000`
**Pattern:** Same SSE streaming approach as VLM-RC-1

---

## SSE Streaming Format

All long-running operations return `StreamingResponse` with `media_type="text/event-stream"`.

Each event:
```
data: {"step": "extracting", "status": "active", "detail": "Frame 12/45", "pct": 27, "elapsed_s": 3.2}\n\n
```

Status values: `active`, `done`, `error`

---

## Endpoints

### Health

```
GET /health
```
Returns available models, GPU status, storage connectivity.
```json
{
  "status": "ok",
  "inference_mode": "local",  // or "remote"
  "gpu_available": false,
  "models": ["sam3d-body-dinov3", "sam3d-body-vith"],
  "supabase": true
}
```

---

### Video Upload

```
POST /upload
Content-Type: multipart/form-data

Fields:
  file: binary (video file)
  sport: string (soccer | basketball | running | other)
  description: string (optional)
  tags: string (optional, comma-separated)
```

Response (SSE stream):
```
data: {"step": "uploading", "status": "active", "detail": "Uploading to storage...", "pct": 50}
data: {"step": "probing", "status": "active", "detail": "Extracting video metadata..."}
data: {"step": "complete", "status": "done", "data": {"clip_id": "abc123", "fps": 30, "duration_s": 32.1, "resolution": "1920x1080"}}
```

---

### YouTube Ingest

```
POST /upload/youtube
Content-Type: application/json

{
  "url": "https://youtube.com/watch?v=...",
  "sport": "soccer",
  "start_s": 10.0,
  "end_s": 25.0
}
```

Response (SSE stream):
```
data: {"step": "searching", "status": "active", "detail": "Fetching video info..."}
data: {"step": "downloading", "status": "active", "detail": "Downloading segment...", "pct": 45}
data: {"step": "encoding", "status": "active", "detail": "Re-encoding with ffmpeg..."}
data: {"step": "uploading", "status": "active", "detail": "Uploading to storage..."}
data: {"step": "complete", "status": "done", "data": {"clip_id": "xyz789", ...}}
```

---

### List Clips

```
GET /clips?sport=soccer&limit=20&offset=0
```

Response:
```json
{
  "clips": [
    {
      "clip_id": "abc123",
      "filename": "chelsea_v_arsenal.mp4",
      "sport": "soccer",
      "recording_fps": 30,
      "clip_duration_s": 32.1,
      "resolution_w": 1920,
      "resolution_h": 1080,
      "source": "youtube",
      "run_count": 3,
      "created_at": "2026-03-15T..."
    }
  ],
  "total": 24
}
```

---

### Delete Clip

```
DELETE /clips/{clip_id}
```

Cascades: removes video from storage, all extractions, frames, inference runs, meshes, insights.

---

### Frame Extraction

```
POST /clips/{clip_id}/extract
Content-Type: application/json

{
  "strategy": "uniform_count",  // all | uniform_fps | uniform_count
  "num_frames": 30,             // for uniform_count
  "fps_target": 10,             // for uniform_fps
  "start_s": 0,
  "end_s": null                 // null = end of video
}
```

Response (SSE stream):
```
data: {"step": "downloading", "status": "active", "detail": "Downloading video from storage..."}
data: {"step": "extracting", "status": "active", "detail": "Frame 12/30", "pct": 40}
data: {"step": "uploading", "status": "active", "detail": "Uploading frames to storage...", "pct": 80}
data: {"step": "complete", "status": "done", "data": {"extraction_id": "...", "frames_extracted": 30}}
```

---

### List Extractions

```
GET /clips/{clip_id}/extractions
```

---

### Get Extraction Frames

```
GET /extractions/{extraction_id}/frames?limit=50&offset=0
```

Returns frame metadata with signed URLs for images.

---

### Run Inference (SAM 3D Body + Tracking)

This is the main analysis endpoint. Combines detection, tracking, and 3D mesh recovery.

```
POST /clips/{clip_id}/infer
Content-Type: application/json

{
  "extraction_id": "...",           // reuse existing frames (optional)
  "model": "sam3d-body-dinov3",     // sam3d-body-dinov3 | sam3d-body-vith | multi-hmr
  "detector": "vitdet",            // vitdet | yolo11 | sam3
  "tracker": "bot-sort",           // bot-sort | byte-track | none
  "confidence_threshold": 0.5,
  "max_persons": 12,
  "frame_strategy": "uniform_count", // if no extraction_id
  "num_frames": 30
}
```

Response (SSE stream):
```
data: {"step": "extracting", "status": "active", "detail": "Extracting 30 frames...", "pct": 10}
data: {"step": "detecting", "status": "active", "detail": "Running person detection...", "pct": 25}
data: {"step": "tracking", "status": "active", "detail": "Tracking 6 persons across 30 frames...", "pct": 35}
data: {"step": "inferring", "status": "active", "detail": "SAM 3D Body: frame 5/30, person 2/6", "pct": 50}
data: {"step": "computing_biomechanics", "status": "active", "detail": "Computing joint angles...", "pct": 85}
data: {"step": "flagging_risks", "status": "active", "detail": "Detecting ACL risk events...", "pct": 90}
data: {"step": "rendering", "status": "active", "detail": "Rendering mesh overlays...", "pct": 95}
data: {"step": "complete", "status": "done", "data": {"inference_run_id": "...", "persons": 6, "frames": 30, "risk_events": 4, "latency_ms": 12500}}
```

---

### Get Inference Run

```
GET /inference/{run_id}
```

Returns full run metadata + summary stats.

---

### Get Tracked Persons

```
GET /inference/{run_id}/persons
```

```json
{
  "persons": [
    {
      "person_id": 0,
      "label": "Player #7",
      "team": "home",
      "color": "#5b7fa6",
      "total_frames": 30,
      "avg_confidence": 0.94,
      "risk_level": "high"
    }
  ]
}
```

---

### Get Biomechanics Timeline

```
GET /inference/{run_id}/biomechanics?person_id=0
```

```json
{
  "person_id": 0,
  "frames": [
    {
      "frame_seq": 0,
      "timestamp_s": 0.0,
      "knee_valgus_l": 4.2,
      "knee_valgus_r": 3.8,
      "knee_flexion_l": 35.0,
      "knee_flexion_r": 38.0,
      "hip_abduction_l": 12.0,
      "trunk_lateral_flexion": 5.0
    }
  ],
  "thresholds": {
    "knee_valgus": 12.0,
    "knee_flexion_min": 30.0,
    "trunk_lateral_flexion": 15.0
  }
}
```

---

### Get Risk Events

```
GET /inference/{run_id}/risks?person_id=0&severity=high
```

```json
{
  "events": [
    {
      "frame_seq": 28,
      "person_id": 0,
      "event_type": "valgus_spike",
      "severity": "high",
      "description": "L knee valgus 14.2° during cutting maneuver",
      "metric_name": "knee_valgus_l",
      "metric_value": 14.2,
      "threshold": 12.0
    }
  ]
}
```

---

### Get Mesh Data (for 3D viewer)

```
GET /inference/{run_id}/mesh?person_id=0&frame_seq=12
```

Returns vertices, faces, cam_t, focal_length for Three.js rendering.

```json
{
  "person_id": 0,
  "frame_seq": 12,
  "vertices": [[x, y, z], ...],
  "faces": [[i, j, k], ...],
  "cam_t": [tx, ty, tz],
  "focal_length": 1200.0,
  "bbox": [x1, y1, x2, y2]
}
```

For timeline scrubbing, use:
```
GET /inference/{run_id}/mesh/timeline?person_id=0
```
Returns lightweight cam_t + joint_positions per frame (no full vertices).

---

### Generate AI Insights

```
POST /inference/{run_id}/insights
Content-Type: application/json

{
  "person_ids": [0, 1],         // empty = all persons
  "model": "claude-sonnet-4-6",
  "focus": "acl_risk"           // acl_risk | shoe_interaction | training | general
}
```

Response (SSE stream):
```
data: {"step": "gathering", "status": "active", "detail": "Collecting biomechanics data..."}
data: {"step": "analyzing", "status": "active", "detail": "Claude is analyzing 30 frames across 2 persons..."}
data: {"step": "complete", "status": "done", "data": {
  "insight_id": "...",
  "risk_level": "high",
  "movement_summary": "The athlete performs a high-speed cutting maneuver at frame 28...",
  "risk_assessment": "Three ACL risk factors detected simultaneously...",
  "shoe_interaction_notes": "The planting foot shows excessive rotational fixation...",
  "training_recommendations": "Focus on neuromuscular control during deceleration...",
  "key_moments": [{"frame": 28, "description": "...", "severity": "high"}]
}}
```

---

### Get Insights

```
GET /inference/{run_id}/insights
```

Returns all AI-generated insights for a run.

---

### Workspaces

```
GET /workspaces
GET /workspace/{name}
PUT /workspace/{name}        — save UI state
DELETE /workspace/{name}
```

---

## Backend Service Architecture

```
backend/
├── main.py                  — FastAPI app, all routes
├── run.py                   — Load env, start uvicorn
├── requirements.txt
├── models/
│   └── schemas.py           — Pydantic request/response models
└── services/
    ├── frame_extractor.py   — OpenCV frame extraction (3 strategies)
    ├── sam3d_service.py      — SAM 3D Body inference (local or remote dispatch)
    ├── tracker_service.py    — BoT-SORT / ByteTrack multi-person tracking
    ├── biomechanics.py       — Joint angle computation from SMPL-X params
    ├── risk_detector.py      — ACL risk event flagging
    ├── insights_service.py   — Claude API for natural language analysis
    └── storage.py            — Supabase storage helpers (upload, signed URLs)
```

---

## Dependencies

```
# requirements.txt
fastapi
uvicorn[standard]
python-multipart
supabase
anthropic
opencv-python-headless
numpy
torch
yt-dlp
slowapi
pydantic
```
