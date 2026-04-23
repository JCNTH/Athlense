# Athlense

## Purpose

Athlense is a sports biomechanics research platform that uses SAM 3D Body (Meta's 3D human mesh recovery model) to analyze athlete movements from video — with a focus on **ACL injury risk assessment** and **shoe design optimization** for an ASICS partnership.

## Core Workflow

1. **Ingest** sports video (soccer games, basketball, running) — broadcast footage, lab recordings, or YouTube clips
2. **Track** multiple athletes across frames using multi-person trackers (BoT-SORT, ByteTrack)
3. **Recover 3D meshes** per person per frame using SAM 3D Body (SMPL-X parametric model)
4. **Extract biomechanics** — joint angles (knee valgus, flexion), ground reaction patterns, temporal phase detection
5. **Flag injury risk** — identify ACL risk factors (valgus > 12°, low flexion at contact, flat-footed landing)
6. **Compare** across models, players, and scenarios

## Target Use Cases

- **ASICS partnership**: Analyze cleat-surface interaction in soccer. Correlate foot/ankle kinematics from SAM 3D with cleat type to design safer studs (especially for female athletes, who have 2-6x higher ACL risk)
- **Multi-person tracking**: Grab random games from the internet (basketball, soccer), apply SAM 3D, study person-to-person interactions (tackles, screens, collisions). Understand when tracking works well vs fails.
- **VR neuromuscular training**: Future integration with Meta Quest for real-time biofeedback during training

## Tech Stack

### Frontend
- Next.js 16 + React 19 + TypeScript
- Tailwind CSS (structural) + inline styles (visual — IsaacGym aesthetic)
- Inter (body, --font-body) + JetBrains Mono (data, --font-mono)
- Warm cream palette (#f4f3ee bg, #fafaf7 surface, #4f5d75 primary)
- No heavy borders — use rgba(0,0,0,0.06) dividers

### Backend (planned)
- FastAPI (Python) — same pattern as VLM-RC-1
- SAM 3D Body inference endpoint
- Frame extraction (OpenCV/ffmpeg)
- Supabase for storage/DB (or local for prototyping)

### ML Models
- **SAM 3D Body** (DINOv3-H+, 840M params) — primary 3D mesh recovery
- **SAM-Body4D** — temporal consistency for video
- **YOLO11** — person detection
- **BoT-SORT / ByteTrack** — multi-person tracking
- **RTMPose** — 2D pose estimation (133 keypoints)

### Infrastructure
- Local: Apple M4 Max, 64GB RAM (CPU inference, frame extraction, UI)
- Remote GPU: CMU lab machine (RTX 5090, 32GB VRAM) at cmumbl@172.24.56.10
- Checkpoints: ~/Desktop/Athlense/checkpoints/

## Design Principles

- **Research-first**: This is a prototyping tool, not a consumer app
- **Minimal UI**: Follow the IsaacGym aesthetic — warm cream, near-invisible borders, inline styles, generous whitespace
- **Video-native**: The primary input is video (not images). Support frame scrubbing, multi-person tracking visualization, temporal analysis
- **Responsive results**: When SAM 3D generates a mesh, show it with proper coloring (like Meta's demo), extractable joint data, and interactive controls
- **3 tabs only**: Library → Workspace → Results

## Related Projects

- **VLM-RC-1** (~/Desktop/VLM-RC-1): Prior research project analyzing CPR quality from video using VLMs. Similar architecture (Next.js + FastAPI + Supabase). The node-based sandbox UI was a good pattern but Athlense uses a simpler 3-tab layout.
- **IsaacGym** (~/Desktop/isaacgym): Reference for UI aesthetic — warm cream palette, inline styles, minimal borders.

## Key Research Context

- 96% of soccer ACL injuries show knee valgus at injury frame
- 85% are non-contact or indirect contact
- Female athletes have 2-6x higher ACL risk (cleats designed from male biomechanics)
- SAM 3D Body achieves 54.8mm MPJPE — good enough for gross movement analysis, not clinical-grade
- Multi-person tracking fails in dense clusters, fast motion, and same-team appearances

## Running

```bash
make install      # Install all deps (activates sam_3d_body conda env for backend)
make backend      # FastAPI on :8000 (auto-activates sam_3d_body conda env)
make frontend-dev # Next.js dev on :3000
make frontend     # Next.js on :3000 (production mode)
make gpu          # Start GPU inference server on CMU machine
```

## Conda Environment

IMPORTANT: The backend MUST run in the `sam_3d_body` conda env. The Makefile handles this automatically. If running manually:

```bash
conda activate sam_3d_body  # Python 3.11, PyTorch 2.10.0 (MPS)
```

## Implementation Status

### Done
- Phase 1: Backend foundation (FastAPI server, Supabase storage, video upload, YouTube ingest, frame extraction)
- Phase 2: Inference pipeline (SAM 3D Body service, IoU tracker, biomechanics computation, risk detection)
- Phase 3: Frontend (API client with SSE, Library page, Workspace 3-panel layout, Results with biomechanics + AI insights)
- Phase 4: AI insights (Claude Sonnet 4.6 integration for natural language biomechanics analysis)
- Interactive 3D mesh viewer (React Three Fiber)

### Remaining
- Supabase SQL migrations (need to run from docs/SUPABASE_SETUP.md)
- GPU inference server deployment on CMU machine
- Phase 5: Compare view, export, workspace persistence
