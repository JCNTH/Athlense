# Multi-Person Selection + Mesh Overlay Fix (Revised)

## Problem
1. Mesh overlay is incorrect — projection math doesn't match SAM3D's Renderer conventions
2. No way to click-select specific people for analysis
3. Max 2 people needed for player-to-player ACL collision analysis

## Root Cause: Incorrect 2D Projection
The backend `project_vertices_2d` is missing two corrections the Renderer applies:
1. `cam_t[0] *= -1.0` (x-flip on camera translation)
2. 180° rotation around X-axis: `(x, y, z)` → `(x, -y, -z)`

Combined, the correct projection is:
```python
z = -(v[2]) + cam_t[2]       # 180° X-rot negates Z; cam_t[2] is depth offset
px = focal * (v[0] + cam_t[0]) / z + cx
py = focal * (-v[1] - cam_t[1]) / z + cy  # 180° X-rot negates Y and ty
```

## Revised Architecture (per reviewer feedback)

```
┌──────────────────────────────────────────────────┐
│ Analyze Page (/acl-pilot)                        │
│                                                  │
│  1. User pauses video on frame of interest       │
│  2. Local YOLO detects people (instant, ~200ms)  │
│  3. Clickable bbox overlays appear               │
│  4. User clicks up to 2 players (FIFO queue)     │
│  5. "Run Analysis" → remote SAM3D with bboxes    │
│  6. Results: fixed mesh overlay + biomechanics   │
│     with Player A / Player B tabs                │
└──────────────────────────────────────────────────┘
```

Key decisions from review:
- **Local YOLO** for detection (not remote ViTDet) — instant, no GPU round-trip
- **Fix projection math** instead of server-side rendering — one function fix
- **Stay file-based** (ACL pilot architecture, not Supabase)
- **Tabs** for Player A/B instead of new dual-panel UI
- **FIFO queue** for person selection — clicking a 3rd deselects the 1st

## Changes (3 phases, ~1 day total)

### Phase A: Fix mesh overlay projection
- Fix `project_vertices_2d` in `acl_soccer_minimal_pipeline.py`
- Fix backend `get_mesh_overlay` endpoint to match
- Fix or use `pred_keypoints_2d` directly for 2D skeleton

### Phase B: Add click-to-select (max 2)
- Add `POST /acl-pilot/detect` endpoint — runs local YOLO on a video frame
- Frontend: show detected bboxes as clickable overlays when video is paused
- Click toggles selection (max 2, FIFO). Color: Player A = blue, Player B = orange
- "Run Analysis" button active after 1+ selections

### Phase C: Dual-person results
- Pass selected bboxes to SAM3D inference
- Add Player A / Player B tab toggle above existing biomechanics panel
- Color-code mesh overlays per player

## File Changes
| File | Change |
|------|--------|
| `backend/main.py` | Add `POST /acl-pilot/detect` (local YOLO), fix mesh-overlay projection |
| `acl_soccer_minimal_pipeline.py` | Fix `project_vertices_2d` |
| `acl-pilot/page.tsx` | Add detection overlay, click-to-select, player tabs |
| `api.ts` | Add `detectPersons()` |

## Constraints
- Max 2 people. FIFO deselect on 3rd click.
- Detection: local YOLO (ultralytics). Inference: remote GPU only.
- Don't modify `sam_3d_body/` package source.
- Stay file-based for ACL pilot.
