"""Run SAM 3D Body inference + solid mesh rendering — macOS compatible."""
import sys
import os
import time
import json
import pickle

os.environ["PYOPENGL_PLATFORM"] = "osmesa"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "sam-3d-body"))

import cv2
import numpy as np
import torch

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "athlense-app", "public", "results")
os.makedirs(OUTPUT_DIR, exist_ok=True)
IMAGE_PATH = os.path.join(os.path.dirname(__file__), "sam-3d-body", "notebook", "images", "dancing.jpg")
CACHE_PATH = os.path.join(OUTPUT_DIR, "inference_cache.pkl")


def render_solid_mesh(img, vertices, faces, cam_t, focal_length, color=(166, 189, 219), alpha=0.6):
    """Render solid colored mesh overlay using OpenCV fillPoly."""
    h, w = img.shape[:2]
    verts_cam = vertices + cam_t[None, :]
    proj_x = (verts_cam[:, 0] * focal_length / verts_cam[:, 2]) + w / 2
    proj_y = (verts_cam[:, 1] * focal_length / verts_cam[:, 2]) + h / 2
    proj_2d = np.stack([proj_x, proj_y], axis=-1)

    overlay = img.copy()
    face_depths = np.mean(verts_cam[faces, 2], axis=1)
    sorted_faces = np.argsort(-face_depths)

    bgr = (color[2], color[1], color[0])
    for fi in sorted_faces:
        tri = faces[fi]
        pts = proj_2d[tri].astype(np.int32)
        if np.any(pts[:, 0] < -100) or np.any(pts[:, 0] > w + 100):
            continue
        if np.any(pts[:, 1] < -100) or np.any(pts[:, 1] > h + 100):
            continue
        edge1 = pts[1] - pts[0]
        edge2 = pts[2] - pts[0]
        if edge1[0] * edge2[1] - edge1[1] * edge2[0] > 0:
            continue
        cv2.fillPoly(overlay, [pts.reshape(-1, 1, 2)], bgr)

    return cv2.addWeighted(img, 1 - alpha, overlay, alpha, 0)


# --- Load or run inference ---
if os.path.exists(CACHE_PATH):
    print("Loading cached inference...")
    with open(CACHE_PATH, "rb") as f:
        cache = pickle.load(f)
    outputs = cache["outputs"]
    faces = cache["faces"]
else:
    print("Running inference (takes ~4 min on CPU)...")
    from sam_3d_body import load_sam_3d_body_hf, SAM3DBodyEstimator
    from tools.build_detector import HumanDetector
    from tools.build_fov_estimator import FOVEstimator

    t0 = time.time()
    model, model_cfg = load_sam_3d_body_hf("facebook/sam-3d-body-dinov3", device="cpu")
    estimator = SAM3DBodyEstimator(
        sam_3d_body_model=model, model_cfg=model_cfg,
        human_detector=HumanDetector(name="vitdet", device="cpu"),
        human_segmentor=None,
        fov_estimator=FOVEstimator(name="moge2", device="cpu"),
    )
    print(f"Model loaded in {time.time() - t0:.1f}s")

    t1 = time.time()
    raw_outputs = estimator.process_one_image(IMAGE_PATH)
    print(f"Inference done in {time.time() - t1:.1f}s — {len(raw_outputs)} person(s)")

    # Cache numpy arrays
    outputs = []
    for o in raw_outputs:
        cached = {}
        for k, v in o.items():
            if hasattr(v, 'cpu'):
                cached[k] = v.cpu().numpy()
            elif hasattr(v, 'numpy'):
                cached[k] = v.numpy()
            else:
                cached[k] = v
        outputs.append(cached)

    raw_faces = estimator.faces
    faces = raw_faces.cpu().numpy() if hasattr(raw_faces, 'cpu') else (raw_faces.numpy() if hasattr(raw_faces, 'numpy') else raw_faces)

    with open(CACHE_PATH, "wb") as f:
        pickle.dump({"outputs": outputs, "faces": faces}, f)
    print("Cached inference results")


# --- Render solid mesh ---
img_cv2 = cv2.imread(IMAGE_PATH)
h, w = img_cv2.shape[:2]
MESH_COLOR = (166, 189, 219)  # Light blue

print("Rendering solid mesh...")
for i, person in enumerate(outputs):
    verts = np.array(person["pred_vertices"])
    cam_t = np.array(person["pred_cam_t"])
    focal = float(person["focal_length"])

    # Overlay on original
    overlay_img = render_solid_mesh(img_cv2, verts, faces, cam_t, focal, color=MESH_COLOR, alpha=0.65)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "overlay.jpg"), overlay_img)

    # Mesh on white background
    white_bg = np.ones_like(img_cv2) * 255
    mesh_white = render_solid_mesh(white_bg, verts, faces, cam_t, focal, color=MESH_COLOR, alpha=1.0)

    # 3-panel: Input | Overlay | Mesh-on-white
    panel_h = 600
    s = panel_h / h
    pw = int(w * s)
    combined = np.hstack([
        cv2.resize(img_cv2, (pw, panel_h)),
        cv2.resize(overlay_img, (pw, panel_h)),
        cv2.resize(mesh_white, (pw, panel_h)),
    ])
    cv2.imwrite(os.path.join(OUTPUT_DIR, f"mesh_person_{i}.jpg"), combined)
    print(f"Saved mesh_person_{i}.jpg")

# Input image
cv2.imwrite(os.path.join(OUTPUT_DIR, "input.jpg"), img_cv2)

# JSON metadata
results_data = [{"person_id": i, "bbox": np.array(p["bbox"]).tolist(), "num_vertices": len(np.array(p["pred_vertices"])), "focal_length": float(p["focal_length"])} for i, p in enumerate(outputs)]
with open(os.path.join(OUTPUT_DIR, "results.json"), "w") as f:
    json.dump(results_data, f, indent=2)

print("Done!")
