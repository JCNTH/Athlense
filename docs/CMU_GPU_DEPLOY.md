# CMU GPU Inference Server — Deployment Plan

**Machine:** `cmumbl@172.24.56.10` — RTX 5090 (32GB), 128GB RAM, Ubuntu 24.04
**Existing:** conda `sam_3d_body` env, SAM 3D Body repo at `~/Code/sam-3d-body/`, detectron2 + MoGe installed
**Goal:** Lightweight FastAPI server that loads the model once, stays in VRAM, serves inference over HTTP

---

## What Already Exists on CMU
- Conda env `sam_3d_body` with PyTorch 2.10 (CUDA 12.8), detectron2, MoGe
- SAM 3D Body repo at `/home/cmumbl/Code/sam-3d-body/`
- HuggingFace token already configured
- **Missing:** checkpoints, FastAPI server code

## Steps (minimal footprint)

### 1. Download checkpoints (~2.5 GB, one-time)
```bash
source ~/anaconda3/etc/profile.d/conda.sh && conda activate sam_3d_body
cd ~/Code/sam-3d-body
python -c "
from huggingface_hub import snapshot_download
snapshot_download('facebook/sam-3d-body-dinov3',
  local_dir='checkpoints/sam-3d-body-dinov3',
  token='YOUR_HUGGINGFACE_TOKEN_HERE')  # set via env var HF_TOKEN, do not hardcode
print('Done')
"
```

### 2. Install FastAPI (tiny — ~2MB)
```bash
pip install fastapi uvicorn python-multipart
```

### 3. Deploy inference server
Create `/home/cmumbl/Code/athlense-inference/server.py` — single file, ~120 lines:
- Loads model on startup into VRAM
- `GET /health` — GPU status + model loaded check
- `POST /infer` — single image inference (base64 in, SMPL-X params out)
- `POST /infer/batch` — batch frames for video processing

### 4. Start server
```bash
cd ~/Code/athlense-inference && bash start.sh
# Runs on port 8001
```

### 5. Connect local backend
Set in `backend/.env`:
```
INFERENCE_MODE=remote
INFERENCE_URL=http://172.24.56.10:8001
```

### 6. Test end-to-end
```bash
curl http://172.24.56.10:8001/health
# Then from local: upload video → run inference → results appear
```

---

## Storage Budget
| Item | Size | Notes |
|------|------|-------|
| DINOv3 checkpoint | ~2.5 GB | One-time download |
| FastAPI + deps | ~2 MB | pip install |
| Server code | <10 KB | Single file |
| **Total** | **~2.5 GB** | Fits in 206 GB free |

No ViT-H variant needed. No SAM3 install needed. No dataset downloads.
