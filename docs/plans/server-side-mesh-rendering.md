# Plan: Server-Side Mesh Rendering (pyrender)

## Problem
Canvas2D triangle approach is fundamentally broken: no z-buffering, no lighting, opacity stacking, terrible performance.

## Solution
Use `Renderer` class (pyrender) server-side during analysis. Composite mesh onto frames, assemble MP4.

## Changes

### 1. Backend: `main.py` — `/acl-pilot/analyze` endpoint

**In the inference loop** (after SAM3D returns, inside the frame loop):

```python
from sam_3d_body.visualization.renderer import Renderer

overlay_dir = out_dir / "overlay"
overlay_dir.mkdir(exist_ok=True)

# Per-frame rendering (after inference)
overlay = frame_bgr.copy()
for person in result["persons"]:
    verts = person.get("vertices", [])
    cam_t = person.get("cam_t", [0, 0, 3])
    focal = person.get("focal_length", 1200.0)
    if not verts:
        continue
    renderer = Renderer(focal_length=focal, faces=np.array(shared_faces))
    overlay_float = renderer(
        np.array(verts), np.array(cam_t), overlay,
        mesh_base_color=(0.651, 0.741, 0.859),
        scene_bg_color=(1, 1, 1),
    )
    overlay = (overlay_float * 255).astype(np.uint8)  # MUST convert back to uint8
cv2.imwrite(str(overlay_dir / f"frame_{i:05d}.jpg"), overlay)  # sequential i, NOT fidx
```

**Critical detail — uint8 between persons**: Renderer expects uint8 input (divides by 255 internally). Output is float32 [0,1]. Must convert back to uint8 after each person before feeding to the next.

**Critical detail — sequential naming**: Use loop counter `i` (0,1,2,...) not `fidx` (100,105,110,...). ffmpeg `%05d` requires contiguous numbering.

**After results save**: Assemble with ffmpeg:
```bash
ffmpeg -y -framerate {fps} -i overlay/frame_%05d.jpg \
  -c:v libx264 -pix_fmt yuv420p -crf 23 -preset fast \
  rendered_video.mp4
```

Set `run_data["has_rendered_video"] = True`.

**Guards**: 
- Empty vertices → `continue`
- Wrap Renderer call in try/except to handle OpenGL failures gracefully
- Use `await asyncio.to_thread(render_fn)` to avoid blocking the event loop

### 2. Frontend: `acl-pilot/page.tsx` — Results view

- Remove Canvas2D mesh drawing code (the useEffect that draws triangles from meshCache)
- Remove `meshCache`, `meshReady`, `canvasRef`, `fetchAclPilotMeshOverlay` calls
- Remove the canvas element overlaid on the source video
- Default to "SAM3D Render" when `has_rendered_video` is true
- Keep the "Source Video" / "SAM3D Render" toggle (already works)

### 3. Frontend: `results/page.tsx`

- Remove `<MeshOverlay>` import and usage (will break build when component is deleted)

### 4. Delete `MeshOverlay.tsx` 

### 5. Cleanup `api.ts`

- Remove `fetchMeshOverlay`, `fetchAclPilotMeshOverlay`, `MeshOverlayData` type
- Keep other API functions intact

## File changes
| File | Action |
|------|--------|
| `backend/main.py` | Add pyrender rendering + ffmpeg assembly in analysis loop |
| `athlense-app/src/app/acl-pilot/page.tsx` | Remove canvas mesh drawing, simplify results view |
| `athlense-app/src/app/results/page.tsx` | Remove MeshOverlay usage |
| `athlense-app/src/components/MeshOverlay.tsx` | Delete |
| `athlense-app/src/lib/api.ts` | Remove mesh overlay fetch functions |
