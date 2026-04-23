"""SAM 3D Body inference service — dispatches to remote GPU or runs local CPU."""
import os
import sys
import base64
import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

def get_inference_mode() -> str:
    """Get inference mode from env. Options: remote, local, off."""
    return os.getenv("INFERENCE_MODE", "remote")

def get_inference_url() -> str:
    return os.getenv("INFERENCE_URL", "http://172.24.56.10:8001")

# ── Local model singleton ──────────────────────────────────
_local_estimator = None
_local_faces = None
_SAM3D_AVAILABLE = None


def _check_sam3d_available() -> bool:
    """Check if SAM 3D Body package is importable."""
    global _SAM3D_AVAILABLE
    if _SAM3D_AVAILABLE is None:
        try:
            # Add sam-3d-body to path if not already there
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            sam3d_path = os.path.join(project_root, "sam-3d-body")
            if sam3d_path not in sys.path:
                sys.path.insert(0, sam3d_path)
            import sam_3d_body  # noqa: F401
            _SAM3D_AVAILABLE = True
        except ImportError:
            _SAM3D_AVAILABLE = False
            logger.warning("SAM 3D Body not available — will use mock data for local inference")
    return _SAM3D_AVAILABLE


def _get_local_estimator():
    """Lazy-load the SAM 3D Body model for local CPU inference."""
    global _local_estimator, _local_faces
    if _local_estimator is not None:
        return _local_estimator, _local_faces

    if not _check_sam3d_available():
        return None, None

    import torch  # noqa: F401
    from sam_3d_body import load_sam_3d_body_hf, SAM3DBodyEstimator
    from tools.build_detector import HumanDetector
    from tools.build_fov_estimator import FOVEstimator

    logger.info("Loading SAM 3D Body model on CPU (this takes ~30-60s)...")
    model, model_cfg = load_sam_3d_body_hf("facebook/sam-3d-body-dinov3", device="cpu")
    estimator = SAM3DBodyEstimator(
        sam_3d_body_model=model,
        model_cfg=model_cfg,
        human_detector=HumanDetector(name="vitdet", device="cpu"),
        human_segmentor=None,
        fov_estimator=FOVEstimator(name="moge2", device="cpu"),
    )

    faces_raw = estimator.faces
    if hasattr(faces_raw, "cpu"):
        _local_faces = faces_raw.cpu().numpy()
    elif hasattr(faces_raw, "numpy"):
        _local_faces = faces_raw.numpy()
    else:
        _local_faces = np.array(faces_raw)

    _local_estimator = estimator
    logger.info("SAM 3D Body model loaded on CPU")
    return _local_estimator, _local_faces


def _generate_mock_person(person_idx: int, img_w: int = 640, img_h: int = 480, frame_idx: int = 0) -> dict:
    """Generate realistic-looking mock inference data for one person.

    Uses frame_idx to create per-frame variation so the mesh animates over time.
    Simulates a walking/cutting motion with knee flexion cycle.
    """
    rng = np.random.RandomState(42 + person_idx * 100 + frame_idx)
    t = frame_idx * 0.15  # animation time parameter

    # Random bounding box (slight drift per frame)
    cx = img_w * (0.3 + 0.4 * person_idx / max(1, 1)) + np.sin(t) * 10
    cy = img_h * 0.5 + np.cos(t * 0.7) * 5
    bw, bh = img_w * 0.2, img_h * 0.7
    bbox = [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]

    # Anatomical joint positions with walking/cutting animation
    n_joints = 127
    joint_positions = rng.randn(n_joints, 3).astype(np.float32) * 0.05  # small noise

    # Base pose + animated deviations
    knee_flex_l = 0.15 * np.sin(t * 2)  # oscillating knee flexion
    knee_flex_r = 0.15 * np.sin(t * 2 + np.pi)  # opposite phase
    hip_swing = 0.05 * np.sin(t)
    trunk_lean = 0.03 * np.sin(t * 0.5)

    joint_positions[0] = [0.0, 0.0, 0.0]                                    # pelvis
    joint_positions[1] = [0.1 + hip_swing, 0.0, 0.0]                        # left hip
    joint_positions[2] = [-0.1 - hip_swing, 0.0, 0.0]                       # right hip
    joint_positions[3] = [trunk_lean, 0.3, 0.0]                             # spine
    joint_positions[4] = [0.1, -0.4, knee_flex_l * 0.3]                     # left knee
    joint_positions[5] = [-0.1, -0.4, knee_flex_r * 0.3]                    # right knee
    joint_positions[7] = [0.1 + 0.02 * np.sin(t), -0.8, knee_flex_l * 0.5] # left ankle
    joint_positions[8] = [-0.1 - 0.02 * np.sin(t), -0.8, knee_flex_r * 0.5]# right ankle
    joint_positions[12] = [trunk_lean * 0.5, 0.55, 0.0]                     # neck
    joint_positions[16] = [0.2, 0.5, 0.04 * np.sin(t)]                      # left shoulder
    joint_positions[17] = [-0.2, 0.5, -0.04 * np.sin(t)]                    # right shoulder

    # Generate body-like vertices around the skeleton
    n_verts = 10475
    base_verts = rng.randn(n_verts, 3).astype(np.float32) * 0.15
    # Cluster vertices around joints to create a humanoid shape
    for j_idx in [0, 1, 2, 3, 4, 5, 7, 8, 12, 16, 17]:
        if j_idx < n_joints:
            cluster_size = n_verts // 12
            start = (j_idx * cluster_size) % n_verts
            end = min(start + cluster_size, n_verts)
            base_verts[start:end] += joint_positions[j_idx]
    vertices = base_verts

    # Camera translation and focal length
    cam_t = np.array([0.0, 0.2, 3.5 + person_idx * 0.5], dtype=np.float32)
    focal_length = 1200.0

    return {
        "person_id": person_idx,
        "bbox": [float(b) for b in bbox],
        "confidence": round(0.85 + rng.random() * 0.14, 3),
        "focal_length": focal_length,
        "cam_t": cam_t.tolist(),
        "vertices": vertices.tolist(),
        "joint_positions": joint_positions.tolist(),
    }


def _generate_mock_result(num_persons: int = 1, img_w: int = 640, img_h: int = 480, frame_idx: int = 0) -> dict:
    """Generate a complete mock inference result for testing without GPU."""
    persons = [_generate_mock_person(i, img_w, img_h, frame_idx=frame_idx) for i in range(num_persons)]
    return {
        "persons": persons,
        "faces": _generate_mock_faces(),
        "latency_ms": 0,
        "device": "mock",
        # Mock generator populates indices 0,1,2,4,5,7,8,12,16,17 — SMPL-X layout.
        "joint_format": "smplx",
    }


def _generate_mock_faces() -> list:
    """Generate mock face indices for mesh rendering."""
    # Simplified: return a small set of triangles
    n_faces = 20908
    rng = np.random.RandomState(99)
    faces = rng.randint(0, 10475, size=(n_faces, 3)).tolist()
    return faces


def _run_local_inference(image_path: str, bboxes: Optional[list] = None) -> dict:
    """Run SAM 3D Body inference locally on CPU."""
    estimator, faces = _get_local_estimator()

    if estimator is None:
        # Fallback to mock data
        logger.info("Using mock inference data (SAM 3D Body not available)")
        import cv2
        img = cv2.imread(image_path)
        h, w = (480, 640) if img is None else img.shape[:2]
        mock_persons = [_generate_mock_person(0, w, h)]
        return {
            "persons": mock_persons,
            "faces": _generate_mock_faces(),
            "latency_ms": 0,
            "device": "mock",
            "joint_format": "smplx",
        }

    import time
    t0 = time.time()

    # Process the image
    raw_outputs = estimator.process_one_image(image_path)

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

        persons.append({
            "person_id": i,
            "bbox": np.array(person.get("bbox", [0, 0, 0, 0])).tolist(),
            "confidence": float(person.get("confidence", 0.9)),
            "focal_length": float(person.get("focal_length", 1200.0)),
            "cam_t": np.array(person.get("pred_cam_t", [0, 0, 3])).tolist(),
            "vertices": np.array(person.get("pred_vertices", [])).tolist(),
            "joint_positions": np.array(person.get("pred_joint_positions", person.get("joint_positions", []))).tolist(),
        })

    latency_ms = int((time.time() - t0) * 1000)
    return {
        "persons": persons,
        "faces": faces.tolist() if isinstance(faces, np.ndarray) else faces,
        "latency_ms": latency_ms,
        "device": "cpu",
        # Real SAM 3D Body returns MHR70 keypoints via pred_keypoints_3d /
        # pred_joint_positions (see backend/scripts/infer_and_render.py).
        "joint_format": "mhr70",
    }


def _run_local_inference_from_b64(image_b64: str, bboxes: Optional[list] = None) -> dict:
    """Decode base64 image to temp file, then run local inference."""
    import tempfile
    img_bytes = base64.b64decode(image_b64)
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp.write(img_bytes)
        tmp_path = tmp.name
    try:
        return _run_local_inference(tmp_path, bboxes)
    finally:
        os.unlink(tmp_path)


# ── Public API ─────────────────────────────────────────────

async def infer_frame(
    image_b64: str,
    bboxes: Optional[list] = None,
    return_vertices: bool = True,
) -> dict:
    """
    Run SAM 3D Body on a single image.

    Args:
        image_b64: base64-encoded JPEG image
        bboxes: optional list of [x1, y1, x2, y2] bounding boxes
        return_vertices: whether to include full vertex arrays

    Returns:
        dict with 'persons' list, 'faces', 'latency_ms', 'device'
    """
    mode = get_inference_mode()

    # Remote first, fall back to local on failure
    if mode == "remote":
        try:
            import httpx
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(
                    f"{get_inference_url()}/infer",
                    json={
                        "image_b64": image_b64,
                        "bboxes": bboxes,
                        "return_vertices": return_vertices,
                        "return_joints_only": not return_vertices,
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                # Remote GPU server wraps SAM 3D Body, which returns MHR70
                # keypoints. Tag the result so main.py routes biomechanics
                # with the correct joint-index layout.
                data.setdefault("joint_format", "mhr70")
                return data
        except Exception as e:
            logger.warning(f"Remote inference failed ({e}), falling back to local")

    if mode != "off":
        try:
            return _run_local_inference_from_b64(image_b64, bboxes)
        except Exception as e:
            logger.warning(f"Local inference failed ({e}), using mock data")

    return _generate_mock_result()


async def infer_batch(
    frames: list[dict],
    bboxes_per_frame: Optional[dict] = None,
    return_vertices: bool = False,
) -> dict:
    """
    Batch inference for video frames.

    Args:
        frames: list of {"seq": int, "image_b64": str}
        bboxes_per_frame: optional dict mapping str(seq) -> list of bboxes
        return_vertices: whether to include full vertex arrays

    Returns:
        dict with 'results' list (per-frame), 'faces', 'total_latency_ms'
    """
    mode = get_inference_mode()

    if mode == "remote":
        try:
            import httpx
            async with httpx.AsyncClient(timeout=300.0) as client:
                resp = await client.post(
                    f"{get_inference_url()}/infer/batch",
                    json={
                        "frames": frames,
                        "bboxes_per_frame": bboxes_per_frame,
                        "return_vertices": return_vertices,
                        "return_joints_only": not return_vertices,
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                data.setdefault("joint_format", "mhr70")
                return data
        except Exception as e:
            logger.warning(f"Remote batch inference failed ({e}), falling back to local")

    if mode == "off":
        return {
            "results": [
                {"seq": f["seq"], "persons": _generate_mock_result()["persons"]}
                for f in frames
            ],
            "faces": [],
            "total_latency_ms": 0,
            "joint_format": "smplx",
        }

    # Local fallback (also reached when remote fails)
    try:
        import time
        t0 = time.time()
        results = []
        all_faces = None
        any_real_inference = False

        for frame_data in frames:
            seq = frame_data["seq"]
            bboxes = None
            if bboxes_per_frame and str(seq) in bboxes_per_frame:
                bboxes = bboxes_per_frame[str(seq)]

            frame_result = _run_local_inference_from_b64(frame_data["image_b64"], bboxes)
            results.append({
                "seq": seq,
                "persons": frame_result["persons"],
            })
            if all_faces is None:
                all_faces = frame_result.get("faces", [])
            if frame_result.get("joint_format") == "mhr70":
                any_real_inference = True

        total_ms = int((time.time() - t0) * 1000)
        return {
            "results": results,
            "faces": all_faces or [],
            "total_latency_ms": total_ms,
            "joint_format": "mhr70" if any_real_inference else "smplx",
        }
    except Exception as e:
        logger.warning(f"Local batch inference failed ({e}), using mock data")
        return {
            "results": [{"seq": f["seq"], "persons": _generate_mock_result()["persons"]} for f in frames],
            "faces": _generate_mock_faces(),
            "total_latency_ms": 0,
            "joint_format": "smplx",
        }
