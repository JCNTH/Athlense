"""
SAM 3D Body GPU inference server.
Deploy on a machine with CUDA GPU. Exposes HTTP API for the Athlense backend.

Usage:
    python inference_server.py            # loads model and serves on 0.0.0.0:8001
    DEVICE=cuda:1 python inference_server.py  # specify GPU device
"""

import base64
import logging
import os
import sys
import tempfile
import time

import numpy as np
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("inference_server")

SAM3D_PATH = os.getenv("SAM3D_PATH", "/home/cmumbl/Code/sam-3d-body")
if SAM3D_PATH not in sys.path:
    sys.path.insert(0, SAM3D_PATH)

DEVICE = os.getenv("DEVICE", "cuda")

app = FastAPI(title="SAM 3D Body Inference Server")

_estimator = None
_faces = None
_model_loaded = False


CKPT_DIR = os.getenv(
    "SAM3D_CKPT_DIR",
    os.path.join(SAM3D_PATH, "checkpoints", "sam-3d-body-dinov3"),
)


def _load_model():
    global _estimator, _faces, _model_loaded
    if _model_loaded:
        return

    import torch
    from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
    from tools.build_detector import HumanDetector
    from tools.build_fov_estimator import FOVEstimator

    ckpt_path = os.path.join(CKPT_DIR, "model.ckpt")
    mhr_path = os.path.join(CKPT_DIR, "assets", "mhr_model.pt")
    logger.info(f"Loading SAM 3D Body from {ckpt_path} on {DEVICE}...")
    t0 = time.time()
    model, model_cfg = load_sam_3d_body(
        checkpoint_path=ckpt_path, mhr_path=mhr_path, device=DEVICE
    )
    _estimator = SAM3DBodyEstimator(
        sam_3d_body_model=model,
        model_cfg=model_cfg,
        human_detector=HumanDetector(name="vitdet", device=DEVICE),
        human_segmentor=None,
        fov_estimator=FOVEstimator(name="moge2", device=DEVICE),
    )

    faces_raw = _estimator.faces
    if hasattr(faces_raw, "cpu"):
        _faces = faces_raw.cpu().numpy()
    elif hasattr(faces_raw, "numpy"):
        _faces = faces_raw.numpy()
    else:
        _faces = np.array(faces_raw)

    _model_loaded = True
    logger.info(f"Model loaded in {time.time() - t0:.1f}s")


class InferRequest(BaseModel):
    image_b64: str
    bboxes: list | None = None
    return_vertices: bool = True
    return_joints_only: bool = False


class BatchInferRequest(BaseModel):
    frames: list[dict]
    bboxes_per_frame: dict | None = None
    return_vertices: bool = False
    return_joints_only: bool = True


def _process_single(image_b64: str, bboxes: list | None, return_vertices: bool) -> dict:
    img_bytes = base64.b64decode(image_b64)
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp.write(img_bytes)
        tmp_path = tmp.name

    try:
        t0 = time.time()
        kwargs = {}
        if bboxes:
            kwargs["bboxes"] = np.array(bboxes, dtype=np.float32)
        raw_outputs = _estimator.process_one_image(tmp_path, **kwargs)
        latency_ms = int((time.time() - t0) * 1000)
    finally:
        os.unlink(tmp_path)

    persons = []
    for i, output in enumerate(raw_outputs):
        person = {}
        for k, v in output.items():
            if hasattr(v, "cpu"):
                person[k] = v.cpu().numpy()
            elif hasattr(v, "numpy"):
                person[k] = v.numpy()
            else:
                person[k] = v

        p = {
            "person_id": i,
            "bbox": np.array(person.get("bbox", [0, 0, 0, 0])).tolist(),
            "confidence": float(person.get("confidence", 0.9)),
            "focal_length": float(person.get("focal_length", 1200.0)),
            "cam_t": np.array(person.get("pred_cam_t", [0, 0, 3])).tolist(),
        }
        if return_vertices:
            p["vertices"] = np.array(person.get("pred_vertices", [])).tolist()
        p["joint_positions"] = np.array(
            person.get("pred_joint_positions", person.get("joint_positions", []))
        ).tolist()
        persons.append(p)

    return {
        "persons": persons,
        "faces": _faces.tolist() if isinstance(_faces, np.ndarray) else _faces,
        "latency_ms": latency_ms,
        "device": DEVICE,
    }


@app.on_event("startup")
def startup():
    _load_model()


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model_loaded, "device": DEVICE}


@app.post("/infer")
def infer(req: InferRequest):
    return _process_single(req.image_b64, req.bboxes, req.return_vertices)


@app.post("/infer/batch")
def infer_batch(req: BatchInferRequest):
    t0 = time.time()
    results = []
    for frame_data in req.frames:
        seq = frame_data["seq"]
        bboxes = None
        if req.bboxes_per_frame and str(seq) in req.bboxes_per_frame:
            bboxes = req.bboxes_per_frame[str(seq)]

        frame_result = _process_single(
            frame_data["image_b64"], bboxes, req.return_vertices
        )
        results.append({"seq": seq, "persons": frame_result["persons"]})

    total_ms = int((time.time() - t0) * 1000)
    return {
        "results": results,
        "faces": _faces.tolist() if isinstance(_faces, np.ndarray) else _faces,
        "total_latency_ms": total_ms,
    }


class RenderFrameRequest(BaseModel):
    image_b64: str
    persons: list[dict]
    faces: list[list[int]]
    mesh_color: list[float] = [0.651, 0.741, 0.859]


_sam_renderer_cls = None


def _get_renderer_cls():
    global _sam_renderer_cls
    if _sam_renderer_cls is None:
        from sam_3d_body.visualization.renderer import Renderer
        _sam_renderer_cls = Renderer
    return _sam_renderer_cls


@app.post("/render")
def render_frame(req: RenderFrameRequest):
    """Render 3D mesh overlays on a single frame using pyrender (GPU/EGL)."""
    import cv2

    RendererCls = _get_renderer_cls()
    faces_np = np.array(req.faces, dtype=np.int64)

    img_bytes = base64.b64decode(req.image_b64)
    nparr = np.frombuffer(img_bytes, np.uint8)
    overlay_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    for person in req.persons:
        verts = person.get("vertices", [])
        cam_t = person.get("cam_t", [0, 0, 3])
        focal = person.get("focal_length", 1200.0)
        if not verts or len(verts) < 10:
            continue
        try:
            renderer = RendererCls(focal_length=focal, faces=faces_np)
            overlay_float = renderer(
                np.array(verts),
                np.array(cam_t),
                overlay_img,
                mesh_base_color=tuple(req.mesh_color),
                scene_bg_color=(1, 1, 1),
            )
            overlay_img = (overlay_float * 255).astype(np.uint8)
        except Exception as e:
            logger.warning(f"Render person failed: {e}")

    _, buf = cv2.imencode(".jpg", overlay_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return {"image_b64": base64.b64encode(buf.tobytes()).decode("utf-8")}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
