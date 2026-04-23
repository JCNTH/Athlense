"""Render SAM 3D Body mesh with proper 3D shading — macOS, no OpenGL."""
import sys
import os
import pickle

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "sam-3d-body"))

import cv2
import numpy as np

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "athlense-app", "public", "results")
IMAGE_PATH = os.path.join(os.path.dirname(__file__), "sam-3d-body", "notebook", "images", "dancing.jpg")
CACHE_PATH = os.path.join(OUTPUT_DIR, "inference_cache.pkl")

if not os.path.exists(CACHE_PATH):
    print("No cache. Run run_sam3d_test.py first.")
    sys.exit(1)

with open(CACHE_PATH, "rb") as f:
    cache = pickle.load(f)
outputs = cache["outputs"]
faces = cache["faces"]
img_cv2 = cv2.imread(IMAGE_PATH)

# Meta demo light blue
BASE_COLOR = np.array([0.65, 0.74, 0.86])  # RGB, matches LIGHT_BLUE in their code


def project_verts(verts, cam_t, focal, w, h):
    vc = verts + cam_t[None, :]
    px = (vc[:, 0] * focal / vc[:, 2]) + w / 2
    py = (vc[:, 1] * focal / vc[:, 2]) + h / 2
    return np.stack([px, py], axis=-1), vc


def render_mesh(img, verts, faces, cam_t, focal, base_color=BASE_COLOR,
                alpha=0.7, light_dirs=None):
    """Render mesh with multi-directional lighting for smooth 3D look."""
    h, w = img.shape[:2]
    proj_2d, verts_cam = project_verts(verts, cam_t, focal, w, h)

    if light_dirs is None:
        light_dirs = [
            (np.array([0.0, -0.2, -1.0]), 0.6),   # front key light
            (np.array([-0.5, -0.3, -0.5]), 0.25),  # left fill
            (np.array([0.5, -0.3, -0.5]), 0.25),   # right fill
        ]

    # Face geometry
    v0 = verts_cam[faces[:, 0]]
    v1 = verts_cam[faces[:, 1]]
    v2 = verts_cam[faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    nlen = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.clip(nlen, 1e-8, None)

    # Multi-light shading
    ambient = 0.4
    diffuse_total = np.zeros(len(faces))
    for ld, intensity in light_dirs:
        ld = ld / np.linalg.norm(ld)
        d = np.clip(np.sum(normals * (-ld[None, :]), axis=1), 0, 1)
        diffuse_total += d * intensity
    shading = np.clip(ambient + diffuse_total, 0, 1)

    # Per-face colors (BGR)
    face_colors = np.zeros((len(faces), 3), dtype=np.uint8)
    for fi in range(len(faces)):
        s = shading[fi]
        face_colors[fi] = (base_color[[2, 1, 0]] * s * 255).astype(np.uint8)

    # Depth sort
    face_z = np.mean(verts_cam[faces, 2], axis=1)
    sorted_idx = np.argsort(-face_z)

    # Backface cull (screen space)
    pts_all = proj_2d[faces]
    e1 = pts_all[:, 1] - pts_all[:, 0]
    e2 = pts_all[:, 2] - pts_all[:, 0]
    cross_2d = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]

    # Render
    mesh_layer = np.zeros_like(img, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.float32)

    for fi in sorted_idx:
        if cross_2d[fi] > 0:
            continue
        tri = pts_all[fi]
        if np.any(np.isnan(tri)) or np.any(np.abs(tri) > 1e6):
            continue
        pts = tri.astype(np.int32).reshape(-1, 1, 2)
        c = face_colors[fi].tolist()
        cv2.fillPoly(mesh_layer, [pts], c)
        cv2.fillPoly(mask, [pts.reshape(-1, 1, 2)], 1.0)

    mask3 = mask[:, :, None]
    result = img.astype(np.float32) * (1 - mask3 * alpha) + mesh_layer.astype(np.float32) * mask3 * alpha
    # Add where mask but no alpha blend (full mesh on bg)
    if alpha >= 1.0:
        result = mesh_layer.astype(np.float32) * mask3 + img.astype(np.float32) * (1 - mask3)
    return np.clip(result, 0, 255).astype(np.uint8)


def render_standalone(verts, faces, focal, img_shape, base_color=BASE_COLOR,
                      bg=(255, 255, 255), rotation=None):
    """Render mesh centered on a background, optionally rotated."""
    h, w = img_shape[:2]
    v = verts.copy()

    # Center mesh
    center = v.mean(axis=0)
    v = v - center

    if rotation is not None:
        v = (rotation @ v.T).T

    # Position mesh in front of camera
    z_range = v[:, 2].max() - v[:, 2].min()
    cam_z = v[:, 2].mean() + z_range * 2.5
    cam_t = np.array([0.0, 0.0, cam_z])

    bg_img = np.full(img_shape, bg, dtype=np.uint8)
    return render_mesh(bg_img, v, faces, cam_t, focal, base_color=base_color, alpha=1.0)


# --- Render ---
h, w = img_cv2.shape[:2]
print("Rendering...")

for i, person in enumerate(outputs):
    verts = np.array(person["pred_vertices"])
    cam_t = np.array(person["pred_cam_t"])
    focal = float(person["focal_length"])

    # Overlay
    overlay = render_mesh(img_cv2, verts, faces, cam_t, focal, alpha=0.7)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "overlay.jpg"), overlay)

    # Front view on white
    front = render_standalone(verts, faces, focal, img_cv2.shape)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "mesh_front.jpg"), front)

    # Side view (90° Y rotation)
    R_side = np.array([
        [0, 0, -1],
        [0, 1,  0],
        [1, 0,  0],
    ], dtype=np.float32)
    side = render_standalone(verts, faces, focal, img_cv2.shape, rotation=R_side)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "mesh_side.jpg"), side)

    # 4-panel
    ph = 500
    s = ph / h
    pw = int(w * s)
    panels = [cv2.resize(x, (pw, ph)) for x in [img_cv2, overlay, front, side]]
    cv2.imwrite(os.path.join(OUTPUT_DIR, f"mesh_person_{i}.jpg"), np.hstack(panels))
    print(f"  mesh_person_{i}.jpg")

cv2.imwrite(os.path.join(OUTPUT_DIR, "input.jpg"), img_cv2)
print("Done!")
