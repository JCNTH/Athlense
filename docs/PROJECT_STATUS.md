# Athlense — Project Status & Remaining Plan

**Date:** 2026-03-16
**Goal:** Sports biomechanics research platform using SAM 3D Body for ACL injury analysis, ASICS shoe design, and multi-person tracking evaluation.

---

## What Has Been Accomplished

### 1. Core Platform Architecture
- **Next.js 16 frontend** — 3-tab UI (Library → Workspace → Results) with Inter font, warm cream palette, inline styling
- **FastAPI backend** — 15+ endpoints with SSE streaming, Supabase integration, CORS
- **Supabase** — 9 tables + 3 storage buckets (videos, frames, meshes) with RLS policies
- **Environment config** — `.env` with remote/local/off inference toggle

### 2. SAM 3D Body Integration
- **Local inference** — SAM 3D Body running on M4 Max (CPU, ~4 min/frame)
- **Remote inference** — GPU server deployed on CMU RTX 5090 (model loaded, ~40ms/frame)
- **Fallback pattern** — `INFERENCE_MODE=remote` tries GPU first, falls back to local CPU
- **8 CUDA patches** applied to Meta's code for CPU/MPS compatibility
- **3D mesh rendering** — OpenCV-based renderer with multi-light shading (coral color)

### 3. Interactive 3D Viewer
- **React Three Fiber** mesh viewer with orbit controls (drag, zoom, pan)
- **API-driven** — loads mesh from `/inference/{run_id}/mesh` endpoint
- **Frame syncing** — scrubber updates both video frame and 3D mesh
- **GPU memory management** — geometry disposal on unmount

### 4. Video Pipeline
- **File upload** — drag-drop + YouTube ingest (yt-dlp with trim)
- **Frame extraction** — 3 strategies (all, uniform_fps, uniform_count) via OpenCV
- **Multi-person tracking** — IoU-based tracker with persistent IDs
- **Batch processing** — frames downloaded and inferred in batches of 10

### 5. Biomechanics Analysis
- **Joint angle computation** — knee valgus, flexion, hip abduction, trunk flexion from SMPL-X joints
- **ACL risk detection** — threshold-based flagging (valgus >12°, flexion <30°, trunk >15°)
- **Three-tier severity** — low/medium/high based on threshold exceedance
- **Sparkline visualization** — SVG charts with threshold overlays and frame markers

### 6. AI Insights (Claude)
- **Anthropic integration** — async Claude Sonnet 4.6 via `AsyncAnthropic`
- **Structured analysis** — movement summary, risk assessment, shoe interaction notes, training recommendations
- **ASICS-specific prompting** — cleat/surface interaction analysis built into the prompt
- **Stored in Supabase** — `analysis_insights` table with token usage tracking

### 7. Code Quality
- **13 code review issues identified and fixed** (memory, batching, error handling, GPU leaks, async)
- **Batch signed URLs** — single Supabase call instead of N+1
- **Streaming uploads** — video files streamed to tempfile, not held in memory twice
- **.gitignore** — secrets, checkpoints, build artifacts excluded

### 8. Research & Documentation
- **Deep research** — SAM3D ecosystem, ACL biomechanics, ASICS tech, multi-person tracking, VR neuromuscular training
- **5 design docs** — Supabase setup, API spec, frontend spec, GPU inference spec, full design spec
- **CLAUDE.md** — project context file for AI assistants
- **CMU GPU deployment guide** — concise, minimal footprint (~2.5 GB)

---

## What Has NOT Been Accomplished (and Why It Matters)

### 1. Real Video Analysis of Soccer Games
**Status:** Not started
**Why it matters:** This is the core ASICS deliverable. We need to analyze actual soccer footage showing tackles, cuts, pivots — the moments ACL injuries happen. The test clips (basketball dunk, soccer 1v1) are stock footage, not real game scenarios.

**Plan:**
- Ingest 3-5 real soccer game clips from YouTube (Premier League, World Cup tackles)
- Run SAM 3D Body on 10-30 frame segments around tackle/cutting moments
- Compare mesh quality across different scenarios (clear vs occluded, 1v1 vs crowd)
- Document when SAM 3D Body succeeds and fails
- **Estimated effort:** 2-3 hours with remote GPU

### 2. Person-to-Person Interaction Analysis
**Status:** Not started
**Why it matters:** The ASICS research requires understanding how athletes interact during injury-prone moments (tackles, collisions, screens). SAM 3D Body processes people independently — we need to analyze the relative biomechanics between two interacting athletes.

**Plan:**
- Add a `POST /clips/{id}/analyze-interaction` endpoint that:
  - Identifies pairs of tracked persons within proximity threshold
  - Computes relative joint angles and distances at contact moments
  - Flags interaction-specific risks (e.g., lateral force on planted foot during tackle)
- Frontend: interaction timeline view showing two persons' biomechanics side-by-side
- **Estimated effort:** 4-6 hours

### 3. Shoe/Cleat Analysis Features
**Status:** Partially done (prompting in AI insights) but no dedicated analysis
**Why it matters:** ASICS needs specific data on how cleat-surface interaction contributes to injury. The current AI insights mention shoes but don't quantify rotational traction or foot-ground angles.

**Plan:**
- Extract foot/ankle specific metrics from SMPL-X joints (foot rotation, ankle inversion, ground contact angle)
- Add a `shoe_analysis` section to the Results page with:
  - Foot rotation at ground contact per frame
  - Estimated rotational resistance based on foot fixation duration
  - Comparison across clips (different cleats/surfaces)
- Integrate into Claude insights with specific ASICS prompt template
- **Estimated effort:** 3-4 hours

### 4. Multi-Person Tracking Evaluation
**Status:** IoU tracker implemented, BoT-SORT not yet integrated
**Why it matters:** The project goal includes documenting "when it does well and when it doesn't." We need real evaluation on game footage with multiple players.

**Plan:**
- Replace IoU tracker with BoT-SORT (pip install boxmot)
- Run on 5+ game clips with varying difficulty (1v1, 3v3, full team)
- Add tracking quality metrics to Results page: ID switches, track fragmentation, coverage
- Document failure modes (occlusion, similar jerseys, camera cuts)
- **Estimated effort:** 4-5 hours

### 5. Quest / VR Neuromuscular Training Integration
**Status:** Research only — no implementation
**Why it matters:** Georgia Tech collaboration goal. Quest alone can't track lower-body biomechanics; needs hybrid approach.

**Plan:**
- Export SMPL-X mesh sequences to GLB format for Quest playback
- Build a simple Unity prototype that loads mesh timelines
- Investigate webcam → MediaPipe → Quest bridge for lower-body tracking
- **Estimated effort:** 2-3 weeks (separate project phase)

### 6. Multi-Model Comparison (Compare View)
**Status:** Placeholder UI, no backend
**Why it matters:** Evaluating SAM 3D Body vs Multi-HMR vs SAM-Body4D on same footage.

**Plan:**
- Run same clip through multiple models
- Store results per model in `inference_runs` (already supports multiple runs per clip)
- Build comparison table + bar charts in Results/Compare view
- **Estimated effort:** 3-4 hours

---

## Priority Order for Remaining Work

| Priority | Task | Time | Impact |
|----------|------|------|--------|
| **1** | Real soccer game analysis (3-5 clips) | 2-3h | Core ASICS deliverable |
| **2** | Shoe/cleat analysis features | 3-4h | ASICS differentiator |
| **3** | Person-to-person interaction | 4-6h | ASICS tackle analysis |
| **4** | BoT-SORT integration + tracking eval | 4-5h | Multi-person quality |
| **5** | Multi-model comparison | 3-4h | Research completeness |
| **6** | VR/Quest prototype | 2-3 weeks | GT collaboration (Phase 2) |

---

## Current System Status

| Component | Status | Notes |
|-----------|--------|-------|
| Frontend (Next.js :3000) | Running | Inter font, session-based UI |
| Backend (FastAPI :8000) | Running | SSE streaming, 15+ endpoints |
| CMU GPU (:8001) | Running | RTX 5090, SAM 3D Body loaded |
| Supabase | Connected | 2 clips, 10 frames, 3 buckets |
| Inference mode | Remote | Falls back to local on failure |
| AI Insights | Ready | Claude Sonnet 4.6 async |
