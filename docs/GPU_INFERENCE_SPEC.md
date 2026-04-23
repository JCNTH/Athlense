# Athlense — GPU Inference Server Specification

**Location:** CMU lab machine `cmumbl@172.24.56.10`
**Hardware:** NVIDIA RTX 5090 (32 GB VRAM), 128 GB RAM, Intel Ultra 9 285K
**Purpose:** Lightweight FastAPI server that runs SAM 3D Body inference on GPU

---

## Architecture

```
Local Backend (localhost:8000)
    │
    │  POST /infer  (sends frames as base64)
    │
    ▼
GPU Inference Server (172.24.56.10:8001)
    │
    ├── Loads SAM 3D Body model on startup (stays in VRAM)
    ├── Receives batch of frames
    ├── Runs detection → mesh recovery per person per frame
    ├── Returns SMPL-X params (vertices, joints, cam_t)
    │
    ▼
Local Backend receives results → computes biomechanics → stores in Supabase
```

---

## Server Setup

### Location
```
/home/cmumbl/Code/athlense-inference/
├── server.py          — FastAPI inference server
├── requirements.txt
└── start.sh           — startup script
```

### Conda Environment
Uses existing `sam_3d_body` environment on the CMU machine.

### Startup
```bash
#!/bin/bash
# start.sh
source ~/anaconda3/etc/profile.d/conda.sh
conda activate sam_3d_body
cd /home/cmumbl/Code/athlense-inference
python server.py
```

---

## API Endpoints

### Health
```
GET /health
```
```json
{
  "status": "ok",
  "gpu": "NVIDIA GeForce RTX 5090",
  "vram_gb": 32,
  "model_loaded": true,
  "model_name": "sam3d-body-dinov3"
}
```

### Single-Image Inference
```
POST /infer
Content-Type: application/json

{
  "image_b64": "...",            // base64 JPEG
  "bboxes": [[x1,y1,x2,y2]],   // optional pre-computed bboxes
  "model": "sam3d-body-dinov3",
  "return_vertices": true,       // include full vertex array
  "return_joints_only": false    // lightweight: just joint positions
}
```

Response:
```json
{
  "persons": [
    {
      "person_id": 0,
      "bbox": [x1, y1, x2, y2],
      "confidence": 0.94,
      "focal_length": 1200.0,
      "cam_t": [tx, ty, tz],
      "vertices": [[x,y,z], ...],         // 18k vertices (if requested)
      "joint_positions": [[x,y,z], ...],   // SMPL-X joints
      "pred_keypoints_2d": [[x,y], ...]
    }
  ],
  "faces": [[i,j,k], ...],  // shared across persons
  "latency_ms": 42,
  "device": "cuda"
}
```

### Batch Inference (for video)
```
POST /infer/batch
Content-Type: application/json

{
  "frames": [
    {"seq": 0, "image_b64": "..."},
    {"seq": 1, "image_b64": "..."}
  ],
  "bboxes_per_frame": {         // optional: from tracker
    "0": [[x1,y1,x2,y2], ...],
    "1": [[x1,y1,x2,y2], ...]
  },
  "model": "sam3d-body-dinov3",
  "return_vertices": false,      // for batch, usually joints-only
  "return_joints_only": true
}
```

Response:
```json
{
  "results": [
    {
      "seq": 0,
      "persons": [...]
    },
    {
      "seq": 1,
      "persons": [...]
    }
  ],
  "faces": [[i,j,k], ...],
  "total_latency_ms": 1260
}
```

---

## Model Loading Strategy

The server loads the model **once at startup** and keeps it in VRAM:

```python
# server.py (simplified)
from fastapi import FastAPI
from sam_3d_body import load_sam_3d_body_hf, SAM3DBodyEstimator
from tools.build_detector import HumanDetector
from tools.build_fov_estimator import FOVEstimator

app = FastAPI()

# Load on startup — stays in VRAM
@app.on_event("startup")
async def load_model():
    global estimator
    model, cfg = load_sam_3d_body_hf("facebook/sam-3d-body-dinov3", device="cuda")
    detector = HumanDetector(name="vitdet", device="cuda")
    fov = FOVEstimator(name="moge2", device="cuda")
    estimator = SAM3DBodyEstimator(
        sam_3d_body_model=model, model_cfg=cfg,
        human_detector=detector, human_segmentor=None,
        fov_estimator=fov,
    )
```

---

## Dispatch from Local Backend

The local backend's `sam3d_service.py` dispatches to the GPU server:

```python
# backend/services/sam3d_service.py
import httpx
import os

INFERENCE_URL = os.getenv("INFERENCE_URL", "http://172.24.56.10:8001")

async def infer_frame(image_b64: str, bboxes=None):
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(f"{INFERENCE_URL}/infer", json={
            "image_b64": image_b64,
            "bboxes": bboxes,
            "return_vertices": True,
        })
        return resp.json()

async def infer_batch(frames: list, bboxes_per_frame=None):
    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(f"{INFERENCE_URL}/infer/batch", json={
            "frames": frames,
            "bboxes_per_frame": bboxes_per_frame,
            "return_joints_only": True,
        })
        return resp.json()
```

---

## Fallback: Local CPU Inference

When `INFERENCE_MODE=local` (no GPU available), the backend runs inference locally on CPU:

```python
if os.getenv("INFERENCE_MODE") == "remote":
    result = await infer_frame(image_b64)
else:
    result = run_local_inference(image_path)  # CPU, ~4 min/frame
```

---

## SSH Tunnel (if needed)

If the CMU machine isn't directly reachable:
```bash
ssh -L 8001:localhost:8001 cmumbl@172.24.56.10
```
Then set `INFERENCE_URL=http://localhost:8001` in backend `.env`.

---

## Deployment Checklist

- [ ] SSH into CMU machine: `ssh cmumbl@172.24.56.10`
- [ ] Clone/copy `athlense-inference/` to `/home/cmumbl/Code/`
- [ ] Download SAM 3D Body checkpoints to CMU machine
- [ ] Install dependencies in `sam_3d_body` conda env
- [ ] Start server: `bash start.sh`
- [ ] Test: `curl http://172.24.56.10:8001/health`
- [ ] Set `INFERENCE_MODE=remote` and `INFERENCE_URL=http://172.24.56.10:8001` in local `backend/.env`
