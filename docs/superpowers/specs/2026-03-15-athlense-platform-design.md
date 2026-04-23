# Athlense Platform — Design Specification

**Date:** 2026-03-15
**Author:** Julian Ng-Thow-Hing + Claude
**Status:** Approved for implementation

---

## 1. Purpose

Athlense is a sports biomechanics research platform that uses SAM 3D Body (Meta's 3D human mesh recovery model) to analyze athlete movements from video. Primary focus: **ACL injury risk assessment** and **shoe design optimization** for an ASICS partnership.

### Use Cases
1. **ASICS partnership** — Analyze cleat-surface interaction in soccer, correlate foot/ankle kinematics with cleat type
2. **Multi-person tracking** — Grab games from YouTube (basketball, soccer), apply SAM 3D, study person-to-person interactions
3. **Neuromuscular training** — Future VR integration with Meta Quest (Georgia Tech)

---

## 2. Architecture

### System Overview

```
Frontend (Next.js :3000)  ←→  Backend (FastAPI :8000)  ←→  GPU Server (CMU :8001)
                                      ↕
                               Supabase (PostgreSQL + Storage)
```

- **Frontend:** Next.js 16 + React 19 + TypeScript + React Three Fiber
- **Backend:** FastAPI (Python 3.11), runs locally on Mac
- **GPU Inference:** Lightweight FastAPI on CMU RTX 5090, model stays in VRAM
- **Storage:** Supabase PostgreSQL + S3-compatible object storage
- **AI Insights:** Claude Sonnet 4.6 via Anthropic API

### Hybrid Inference Pattern
- Backend runs locally (frame extraction, tracking, biomechanics computation)
- SAM 3D Body inference dispatched to CMU GPU server via HTTP
- Fallback to local CPU inference when GPU unavailable (~4 min/frame vs ~40ms)

---

## 3. Data Flow

```
Upload Video (file or YouTube)
  → Frame Extraction (OpenCV, 3 strategies)
    → Person Detection (ViTDet / YOLO11)
      → Multi-Person Tracking (BoT-SORT / ByteTrack)
        → SAM 3D Body (per-person, per-frame mesh recovery) [GPU]
          → Biomechanics Computation (joint angles from SMPL-X)
            → Risk Event Flagging (ACL thresholds)
              → AI Insights (Claude analysis)
                → Results Display (3D viewer, charts, narratives)
```

---

## 4. Database Schema

**9 tables** in Supabase PostgreSQL:

| Table | Purpose |
|-------|---------|
| `clips` | Video metadata (filename, sport, fps, duration, resolution) |
| `frame_extractions` | Frame sampling job metadata (strategy, count) |
| `extracted_frames` | Per-frame metadata (timestamp, storage path) |
| `inference_runs` | SAM 3D Body run config + results summary |
| `tracked_persons` | Per-person tracking identity (label, team, color) |
| `mesh_frames` | Per-person, per-frame 3D mesh + precomputed joint angles |
| `risk_events` | Flagged ACL injury risk moments |
| `analysis_insights` | Claude-generated natural language analysis |
| `workspaces` | Saved UI state |

**3 storage buckets:** `videos`, `frames`, `meshes`

Full schema: see `docs/SUPABASE_SETUP.md`

---

## 5. API Endpoints

| Method | Endpoint | Type | Purpose |
|--------|----------|------|---------|
| GET | `/health` | REST | System status |
| POST | `/upload` | SSE | File upload |
| POST | `/upload/youtube` | SSE | YouTube ingest with trim |
| GET | `/clips` | REST | List clips |
| DELETE | `/clips/{id}` | REST | Delete clip + cascade |
| POST | `/clips/{id}/extract` | SSE | Frame extraction |
| GET | `/clips/{id}/extractions` | REST | List extractions |
| POST | `/clips/{id}/infer` | SSE | Full pipeline (detect → track → mesh → biomech → risk) |
| GET | `/inference/{id}` | REST | Run metadata |
| GET | `/inference/{id}/persons` | REST | Tracked persons |
| GET | `/inference/{id}/biomechanics` | REST | Joint angle timeseries |
| GET | `/inference/{id}/risks` | REST | Risk events |
| GET | `/inference/{id}/mesh` | REST | Mesh data for 3D viewer |
| POST | `/inference/{id}/insights` | SSE | Generate AI insights |
| GET | `/inference/{id}/insights` | REST | Retrieve insights |

Full spec: see `docs/API_SPEC.md`

---

## 6. Frontend Design

### 3 Tabs

**Library** (`/`) — Upload videos (file + YouTube), browse clips, click to analyze

**Workspace** (`/workspace?clip={id}`) — Three-panel layout:
- Left: config (model, tracker, params, run button)
- Center: video viewer with bbox overlays + interactive 3D mesh viewer (toggle)
- Right: tracked persons list, per-person metrics, mini sparkline

**Results** (`/results?run={id}`) — Three sub-views (pill toggle):
- Biomechanics: joint metrics table, sparklines with thresholds, risk events
- AI Insights: Claude-generated cards (movement summary, risk assessment, shoe notes, training recs)
- Compare: multi-model comparison tables + bar charts

### Design System
- **Font:** Plus Jakarta Sans (body) + IBM Plex Mono (data)
- **Palette:** Warm cream (#f4f3ee bg, #fafaf7 surface, #4f5d75 primary)
- **Borders:** rgba(0,0,0,0.06) — near invisible
- **Styling:** Inline styles (matching IsaacGym aesthetic)

Full spec: see `docs/FRONTEND_SPEC.md`

---

## 7. GPU Inference Server

Lightweight FastAPI on CMU machine (`cmumbl@172.24.56.10`):
- Loads SAM 3D Body model on startup, keeps in VRAM
- Two endpoints: `/infer` (single image) and `/infer/batch` (video frames)
- Returns SMPL-X params (vertices, joints, cam_t, focal_length)
- ~40ms/frame on RTX 5090

Full spec: see `docs/GPU_INFERENCE_SPEC.md`

---

## 8. AI Insights (Claude Integration)

The insights service sends biomechanics timeseries + risk events to Claude Sonnet 4.6 and receives structured analysis:

**Prompt structure:**
```
System: You are a sports biomechanics analyst specializing in ACL injury prevention.

User: Analyze this {sport} footage. {N} persons tracked across {M} frames.

Person {id} ({label}, {team}):
- Knee valgus timeline: [frame, value]...
- Knee flexion timeline: [frame, value]...
- Risk events: [frame, type, severity]...
- Peak valgus: {val}° at frame {f} (threshold: 12°)
- Min flexion: {val}° at frame {f} (threshold: 30°)

Provide:
1. Movement analysis summary (2-3 sentences)
2. ACL injury risk assessment with specific frame references
3. Cleat/shoe interaction analysis (for ASICS research)
4. Training recommendations for injury prevention
5. Key moments to review (frame numbers + descriptions)
```

**Output sections:**
- `movement_summary` — what's happening biomechanically
- `risk_assessment` — narrative ACL risk analysis
- `shoe_interaction_notes` — ASICS-specific cleat/surface analysis
- `training_recommendations` — neuromuscular training suggestions
- `key_moments` — [{frame, description, severity}]

---

## 9. Implementation Order

### Phase 1: Backend Foundation
1. FastAPI server with health endpoint
2. Supabase connection + storage helpers
3. Video upload (file + YouTube via yt-dlp)
4. Frame extraction service (3 strategies)

### Phase 2: Inference Pipeline
5. SAM 3D Body service (local CPU mode first)
6. Multi-person tracking (BoT-SORT)
7. Biomechanics computation (joint angles from SMPL-X)
8. Risk event flagging

### Phase 3: Frontend
9. API client (`src/lib/api.ts`)
10. Library page (upload + clip list)
11. Workspace page (3-panel layout)
12. Results page (biomechanics + insights + compare)
13. Interactive 3D mesh viewer with frame syncing

### Phase 4: GPU + AI
14. GPU inference server on CMU machine
15. Remote dispatch from local backend
16. Claude insights integration
17. Insights UI cards

### Phase 5: Research Features
18. Multi-model comparison
19. Export (JSON/CSV)
20. Workspace persistence

---

## 10. Dependencies

### Backend
```
fastapi, uvicorn[standard], python-multipart, supabase
anthropic, httpx, opencv-python-headless, numpy, torch
yt-dlp, slowapi, pydantic
```

### Frontend
```
next, react, react-dom, typescript
@react-three/fiber, @react-three/drei, three
tailwindcss, @tailwindcss/postcss
```

### GPU Server
```
fastapi, uvicorn, torch (CUDA), sam_3d_body (from repo)
detectron2, moge, numpy, opencv-python-headless
```

---

## 11. Environment Variables

### Backend (`backend/.env`)
```
SUPABASE_URL, SUPABASE_ANON_KEY, SUPABASE_SERVICE_ROLE_KEY
ANTHROPIC_API_KEY, HF_TOKEN
INFERENCE_MODE=local|remote
INFERENCE_URL=http://172.24.56.10:8001
API_HOST=0.0.0.0, API_PORT=8000
CORS_ORIGINS=http://localhost:3000
```

### Frontend (`athlense-app/.env.local`)
```
NEXT_PUBLIC_API_URL=http://localhost:8000
NEXT_PUBLIC_SUPABASE_URL, NEXT_PUBLIC_SUPABASE_ANON_KEY
```
