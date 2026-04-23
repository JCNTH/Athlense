#!/usr/bin/env python3
"""SAM 3D-Body inference + mesh rendering — runs on the GPU lab machine.

Legacy usage (bbox-only, no masks):
    conda run -n sam_3d_body python infer_and_render.py \
        --input-dir /tmp/athlense-jobs/abc123/ \
        --output /tmp/athlense-jobs/abc123/results.json \
        --overlay-dir /tmp/athlense-jobs/abc123/overlay \
        --bboxes-file /tmp/athlense-jobs/abc123/bboxes.json

Merged ACL-pilot usage (SAM 2 video propagation → mask-conditioned SAM 3D):
    conda run -n sam_3d_body python infer_and_render.py \
        --input-dir /tmp/athlense-jobs/abc123/ \
        --output /tmp/athlense-jobs/abc123/results.json \
        --overlay-dir /tmp/athlense-jobs/abc123/overlay \
        --anchor-bboxes-file /tmp/athlense-jobs/abc123/anchor_bboxes.json \
        --anchor-frame-seq 0 \
        --use-sam2-video

anchor_bboxes.json contains the 2 user-picked bboxes at the anchor frame:
    [[x1,y1,x2,y2], [x1,y1,x2,y2]]
anchor_frame_seq is the sequence index in the extracted frames dir.

Progress is printed to stdout (parsed by backend/services/ssh_sam3d.py):
    PROGRESS:sam2:n/total:detail       (SAM 2 video propagation)
    PROGRESS:sam3d:n/total:detail      (SAM 3D-Body per-frame inference)
    PROGRESS:n/total:detail            (legacy — still emitted for compat)
    DONE
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def _bbox_iou(a: list, b: list) -> float:
    """Axis-aligned IoU between two [x1,y1,x2,y2] boxes."""
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter == 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _run_pipeline(
    frame_paths: list[Path],
    bboxes: list | None,
    overlay_dir: str | None,
    fps: float,
    instrument_path: str | None = None,
) -> dict:
    import cv2
    import numpy as np

    code_dir = os.environ.get("SAM3D_CODE_DIR", "/home/cmumbl/Code/sam-3d-body")
    checkpoint = os.environ.get(
        "SAM3D_CHECKPOINT",
        f"{code_dir}/checkpoints/sam-3d-body-dinov3/model.ckpt",
    )
    mhr_path = os.environ.get(
        "SAM3D_MHR_PATH",
        f"{code_dir}/checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt",
    )

    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)

    config_link = Path(code_dir) / "model_config.yaml"
    config_src = Path(checkpoint).parent / "model_config.yaml"
    if not config_link.exists() and config_src.exists():
        config_link.symlink_to(config_src)

    import torch
    from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
    from tools.build_detector import HumanDetector

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"Loading SAM 3D-Body on {device}...", file=sys.stderr)

    model, model_cfg = load_sam_3d_body(checkpoint, device=device, mhr_path=mhr_path)
    estimator = SAM3DBodyEstimator(
        sam_3d_body_model=model,
        model_cfg=model_cfg,
        human_detector=HumanDetector(name="vitdet", device=device),
    )
    print(f"Model loaded", file=sys.stderr)

    faces_np = np.array(estimator.faces, dtype=np.int64)
    bboxes_np = np.array(bboxes, dtype=np.float32) if bboxes else None

    Renderer = None
    if overlay_dir:
        os.makedirs(overlay_dir, exist_ok=True)
        try:
            from sam_3d_body.visualization.renderer import Renderer as _R
            Renderer = _R
        except ImportError as e:
            print(f"WARNING: Renderer unavailable: {e}", file=sys.stderr)
            overlay_dir = None

    # Distinct mesh colors per person (RGB 0-1 for pyrender, matched to frontend PERSON_COLORS)
    PERSON_MESH_COLORS = [
        (0.0, 0.467, 0.8),    # #0077cc blue
        (0.8, 0.333, 0.0),    # #cc5500 orange
        (0.482, 0.176, 0.545),  # #7b2d8b purple
        (0.176, 0.545, 0.306),  # #2d8b4e green
        (0.545, 0.420, 0.176),  # #8b6b2d brown
        (0.176, 0.420, 0.545),  # #2d6b8b teal
    ]
    # BGR colors for cv2 text/rectangle (matched to above)
    PERSON_BGR_COLORS = [
        (204, 119, 0),    # blue
        (0, 85, 204),     # orange
        (139, 45, 123),   # purple
        (78, 139, 45),    # green
        (45, 107, 139),   # brown
        (139, 107, 45),   # teal
    ]
    total = len(frame_paths)
    frames_out: list[dict] = []

    instrument_fh = None
    if instrument_path:
        try:
            Path(instrument_path).parent.mkdir(parents=True, exist_ok=True)
            instrument_fh = open(instrument_path, "w")
        except Exception as e:
            print(f"WARNING: could not open instrument log {instrument_path}: {e}", file=sys.stderr)
            instrument_fh = None

    for i, fpath in enumerate(frame_paths):
        parts = fpath.stem.split("_")
        ts = 0.0
        if len(parts) >= 3:
            try:
                ts = float(parts[2])
            except ValueError:
                pass

        print(f"PROGRESS:{i + 1}/{total}:SAM 3D Body: frame {i + 1}/{total}")
        sys.stdout.flush()

        img = cv2.imread(str(fpath))
        if img is None:
            print(f"WARNING: Could not read {fpath}", file=sys.stderr)
            continue

        h, w = img.shape[:2]
        try:
            kwargs = {"bbox_thr": 0.3}
            if bboxes_np is not None:
                kwargs["bboxes"] = bboxes_np
            outputs = estimator.process_one_image(img, **kwargs)
        except Exception as e:
            print(f"WARNING: Inference failed frame {i+1}: {e}", file=sys.stderr)
            continue

        if not outputs:
            if instrument_fh is not None:
                instrument_fh.write(json.dumps({
                    "frame_index": i,
                    "img_w": w,
                    "img_h": h,
                    "detections_post_nms": 0,
                    "meshes_returned": 0,
                    "bboxes_input": int(bboxes_np.shape[0]) if bboxes_np is not None else 0,
                    "bbox_ious_pairwise": [],
                    "bbox_area_ratios": [],
                    "mesh_pelvis_z": [],
                    "joint_format": "mhr70",
                }) + "\n")
                instrument_fh.flush()
            if overlay_dir:
                cv2.imwrite(
                    os.path.join(overlay_dir, f"frame_{i:05d}.jpg"),
                    img, [cv2.IMWRITE_JPEG_QUALITY, 92],
                )
            continue

        persons_data = []
        overlay_img = img.copy() if overlay_dir and Renderer else None

        for pi, person in enumerate(outputs):
            cam_t = person.get("pred_cam_t")
            focal = person.get("focal_length")
            verts = person.get("pred_vertices")
            bbox = person.get("bbox")
            kpts_3d = person.get("pred_keypoints_3d")

            cam_t_list = cam_t.tolist() if hasattr(cam_t, "tolist") else list(cam_t) if cam_t is not None else [0, 0, 3]
            focal_val = float(focal) if focal is not None else 1200.0
            bbox_list = bbox.tolist() if hasattr(bbox, "tolist") else list(bbox) if bbox is not None else [0, 0, 0, 0]
            conf = float(person.get("confidence", 0.9))

            joints_3d = []
            if kpts_3d is not None:
                kpts = np.array(kpts_3d) if not isinstance(kpts_3d, np.ndarray) else kpts_3d
                joints_3d = kpts.tolist()

            persons_data.append({
                "person_id": pi,
                "bbox": bbox_list,
                "confidence": round(conf, 3),
                "focal_length": round(focal_val, 2),
                "cam_t": [round(float(v), 4) for v in cam_t_list],
                "joint_positions": joints_3d,
            })

            if overlay_img is not None and verts is not None and Renderer is not None:
                mesh_color = PERSON_MESH_COLORS[pi % len(PERSON_MESH_COLORS)]
                try:
                    renderer = Renderer(focal_length=focal_val, faces=estimator.faces)
                    overlay_float = renderer(
                        verts if isinstance(verts, np.ndarray) else np.array(verts),
                        cam_t if isinstance(cam_t, np.ndarray) else np.array(cam_t_list),
                        overlay_img,
                        mesh_base_color=mesh_color,
                        scene_bg_color=(1, 1, 1),
                    )
                    overlay_img = (overlay_float * 255).astype(np.uint8)
                except Exception as e:
                    print(f"WARNING: Render failed person {pi} frame {i+1}: {e}", file=sys.stderr)

            # Draw person label above the detection bbox (no rectangle, just text)
            if overlay_img is not None and bbox is not None:
                bgr = PERSON_BGR_COLORS[pi % len(PERSON_BGR_COLORS)]
                bx1, by1 = int(bbox_list[0]), int(bbox_list[1])
                bx2 = int(bbox_list[2])
                label = f"P{pi}"
                label_x = (bx1 + bx2) // 2 - 10
                label_y = max(20, by1 - 6)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(overlay_img, (label_x - 2, label_y - th - 4), (label_x + tw + 4, label_y + 2), bgr, -1)
                cv2.putText(overlay_img, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        frames_out.append({
            "frame_index": i,
            "frame_idx": int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else i,
            "timestamp_s": ts,
            "img_w": w,
            "img_h": h,
            "persons": persons_data,
        })

        if instrument_fh is not None:
            bboxes_final = [p["bbox"] for p in persons_data]
            pairwise_ious = []
            for idx_a in range(len(bboxes_final)):
                for idx_b in range(idx_a + 1, len(bboxes_final)):
                    pairwise_ious.append({
                        "a": idx_a,
                        "b": idx_b,
                        "iou": round(_bbox_iou(bboxes_final[idx_a], bboxes_final[idx_b]), 4),
                    })
            img_area = float(w * h) if w > 0 and h > 0 else 1.0
            bbox_area_ratios = []
            for b in bboxes_final:
                area = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
                bbox_area_ratios.append(round(area / img_area, 4))
            mesh_pelvis_z = [round(float(p["cam_t"][2]), 4) for p in persons_data]
            instrument_fh.write(json.dumps({
                "frame_index": i,
                "img_w": w,
                "img_h": h,
                "bboxes_input": int(bboxes_np.shape[0]) if bboxes_np is not None else 0,
                "detections_post_nms": len(outputs),
                "meshes_returned": len(persons_data),
                "bbox_ious_pairwise": pairwise_ious,
                "bbox_area_ratios": bbox_area_ratios,
                "mesh_pelvis_z": mesh_pelvis_z,
                "joint_format": "mhr70",
            }) + "\n")
            instrument_fh.flush()

        if overlay_img is not None:
            cv2.imwrite(
                os.path.join(overlay_dir, f"frame_{i:05d}.jpg"),
                overlay_img, [cv2.IMWRITE_JPEG_QUALITY, 92],
            )

    # Assemble overlay video with ffmpeg
    overlay_mp4 = None
    if overlay_dir and len(os.listdir(overlay_dir)) > 0:
        overlay_mp4 = str(Path(overlay_dir).parent / "overlay.mp4")
        playback_fps = max(2.0, min(fps, 8.0))
        print(f"PROGRESS:{total}/{total}:Assembling overlay video...", flush=True)
        ff = subprocess.run(
            [
                "ffmpeg", "-y", "-framerate", str(playback_fps),
                "-i", f"{overlay_dir}/frame_%05d.jpg",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-crf", "23", "-preset", "fast",
                overlay_mp4,
            ],
            capture_output=True, text=True, timeout=120,
        )
        if ff.returncode != 0:
            print(f"WARNING: ffmpeg failed: {ff.stderr[:300]}", file=sys.stderr)
            overlay_mp4 = None

    if instrument_fh is not None:
        instrument_fh.close()

    return {
        "model_name": "sam3d_body",
        "frames": frames_out,
        "has_overlay_video": overlay_mp4 is not None,
        "fps": fps,
        "joint_format": "mhr70",
    }


def _prepare_sam2_frames_dir(frame_paths: list, parent: Path) -> Path:
    """SAM 2 video predictor wants frames named `00000.jpg`, `00001.jpg`, ...
    in their own directory. Symlink the existing frames into a sidecar dir
    with that naming. Returns the sidecar path."""
    sam2_dir = parent / "sam2_frames"
    sam2_dir.mkdir(exist_ok=True)
    for i, fp in enumerate(frame_paths):
        link = sam2_dir / f"{i:05d}.jpg"
        if not link.exists():
            link.symlink_to(fp.resolve())
    return sam2_dir


# Per-person BGR colors for mask tinting (matches pyrender mesh colors)
_MASK_BGR_COLORS = [
    (204, 119, 0),    # P0 blue
    (0, 85, 204),     # P1 orange
    (139, 45, 123),   # P2 purple
    (78, 139, 45),    # P3 green
    (45, 107, 139),   # P4 brown
    (139, 107, 45),   # P5 teal
]


def _draw_bboxes_frame(img, bboxes_with_ids: list) -> "np.ndarray":
    """Return a copy of img with colored labeled bboxes drawn per person."""
    import cv2
    import numpy as np

    out = img.copy()
    for p_id, bbox in bboxes_with_ids:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        color = _MASK_BGR_COLORS[p_id % len(_MASK_BGR_COLORS)]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"P{p_id}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(out, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(out, label, (x1 + 3, max(th, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2)
    return out


def _compose_mask_overlay(img, masks_with_ids: list) -> "np.ndarray":
    """Alpha-blend per-person masks onto img using color-coded fills."""
    import numpy as np

    if not masks_with_ids:
        return img.copy()
    overlay = img.copy().astype(np.float32)
    for p_id, mask in masks_with_ids:
        color = _MASK_BGR_COLORS[p_id % len(_MASK_BGR_COLORS)]
        colored = np.zeros_like(overlay)
        for c in range(3):
            colored[..., c] = mask.astype(np.float32) * color[c]
        m3 = mask[..., None].astype(bool)
        overlay = np.where(m3, overlay * 0.45 + colored * 0.55, overlay)
    return overlay.clip(0, 255).astype(np.uint8)


def _label_strip(img, text: str) -> "np.ndarray":
    """Add a black header bar with white text to the top of img."""
    import cv2

    out = img.copy()
    h, w = out.shape[:2]
    bar_h = max(24, h // 20)
    import numpy as np  # noqa: F401 (used implicitly via cv2)
    cv2.rectangle(out, (0, 0), (w, bar_h), (0, 0, 0), -1)
    cv2.putText(out, text, (8, int(bar_h * 0.7)), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1)
    return out


def _match_yolo_to_mask(
    yolo_boxes: "np.ndarray", mask_bbox: tuple, iou_min: float = 0.3
):
    """Return the YOLO bbox with best IoU overlap to mask_bbox, or None.
    W4 fix: SAM 3D was trained on YOLO-style loose bboxes; we want those rather
    than tight mask-derived rectangles for the `bboxes=` argument."""
    import numpy as np

    if len(yolo_boxes) == 0:
        return None
    mx1, my1, mx2, my2 = mask_bbox
    best_iou = 0.0
    best_bbox = None
    for yb in yolo_boxes:
        yx1, yy1, yx2, yy2 = yb
        ix1, iy1 = max(mx1, yx1), max(my1, yy1)
        ix2, iy2 = min(mx2, yx2), min(my2, yy2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        area_m = max(1, (mx2 - mx1) * (my2 - my1))
        area_y = max(1, (yx2 - yx1) * (yy2 - yy1))
        union = area_m + area_y - inter
        iou = inter / union if union > 0 else 0
        if iou > best_iou and iou >= iou_min:
            best_iou = iou
            best_bbox = np.array(yb, dtype=np.float32)
    return best_bbox


def _loose_dilate(mask_bbox: tuple, scale: float = 1.25, img_w: int = 0, img_h: int = 0):
    """Dilate a tight mask-rectangle to a looser YOLO-ish bbox, clamped to image."""
    import numpy as np

    x1, y1, x2, y2 = mask_bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = (x2 - x1) * scale, (y2 - y1) * scale
    nx1 = max(0, cx - w / 2)
    ny1 = max(0, cy - h / 2)
    nx2 = min(img_w if img_w else cx + w, cx + w / 2)
    ny2 = min(img_h if img_h else cy + h, cy + h / 2)
    return np.array([nx1, ny1, nx2, ny2], dtype=np.float32)


def _run_sam2_video_pipeline(
    frame_paths: list,
    anchor_bboxes: list,
    anchor_frame_seq: int,
    overlay_dir: str | None,
    fps: float,
    instrument_path: str | None = None,
    ablation: bool = False,
) -> dict:
    """Merged ACL-pilot pipeline (SAM 2 video → mask-conditioned SAM 3D).

    Seeds SAM 2 video predictor with user-picked bboxes at anchor frame,
    propagates masks forward + backward, then feeds (YOLO-matched bbox, SAM 2 mask)
    to SAM 3D-Body with use_mask=True.
    """
    import cv2
    import numpy as np
    import torch

    code_dir = os.environ.get("SAM3D_CODE_DIR", "/home/cmumbl/Code/sam-3d-body")
    checkpoint = os.environ.get(
        "SAM3D_CHECKPOINT",
        f"{code_dir}/checkpoints/sam-3d-body-dinov3/model.ckpt",
    )
    mhr_path = os.environ.get(
        "SAM3D_MHR_PATH",
        f"{code_dir}/checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt",
    )
    sam2_dir = os.environ.get("SAM2_DIR", "/home/cmumbl/Code/samurai/sam2")
    sam2_ckpt = os.environ.get(
        "SAM2_CHECKPOINT",
        f"{sam2_dir}/checkpoints/sam2.1_hiera_large.pt",
    )
    sam2_cfg = os.environ.get("SAM2_CONFIG", "configs/sam2.1/sam2.1_hiera_l.yaml")
    yolo_weights = os.environ.get("YOLO_WEIGHTS", "/home/cmumbl/Code/samurai/yolo11x.pt")

    # Make both codebases importable
    for p in (code_dir, sam2_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    config_link = Path(code_dir) / "model_config.yaml"
    config_src = Path(checkpoint).parent / "model_config.yaml"
    if not config_link.exists() and config_src.exists():
        config_link.symlink_to(config_src)

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    total = len(frame_paths)

    # ── Load YOLO ──
    print(f"PROGRESS:sam2:0/{total}:Loading YOLO11x...", flush=True)
    from ultralytics import YOLO
    yolo = YOLO(yolo_weights)

    # ── Load SAM 2 video predictor ──
    print(f"PROGRESS:sam2:0/{total}:Loading SAM 2 video predictor...", flush=True)
    from sam2.build_sam import build_sam2_video_predictor
    sam2_predictor = build_sam2_video_predictor(sam2_cfg, sam2_ckpt, device=device)

    # ── Load SAM 3D-Body (mask-aware; no human_segmentor needed since we supply masks) ──
    print(f"PROGRESS:sam2:0/{total}:Loading SAM 3D-Body...", flush=True)
    from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
    from tools.build_detector import HumanDetector

    model, model_cfg = load_sam_3d_body(checkpoint, device=device, mhr_path=mhr_path)
    estimator = SAM3DBodyEstimator(
        sam_3d_body_model=model,
        model_cfg=model_cfg,
        human_detector=HumanDetector(name="vitdet", device=device),
    )

    Renderer = None
    if overlay_dir:
        os.makedirs(overlay_dir, exist_ok=True)
        try:
            from sam_3d_body.visualization.renderer import Renderer as _R
            Renderer = _R
        except ImportError as e:
            print(f"WARNING: Renderer unavailable: {e}", file=sys.stderr)
            overlay_dir = None

    # ── Seed SAM 2 video state and propagate ──
    sam2_input_dir = _prepare_sam2_frames_dir(
        frame_paths, Path(frame_paths[0]).parent,
    )
    print(f"PROGRESS:sam2:0/{total}:Initializing SAM 2 state on {total} frames...", flush=True)
    state = sam2_predictor.init_state(video_path=str(sam2_input_dir))

    anchor_seq = max(0, min(anchor_frame_seq, total - 1))
    for p_id, bbox in enumerate(anchor_bboxes):
        sam2_predictor.add_new_points_or_box(
            inference_state=state,
            frame_idx=anchor_seq,
            obj_id=p_id,
            box=np.array(bbox, dtype=np.float32),
        )

    masks_by_frame: dict[int, dict[int, np.ndarray]] = {}
    scores_by_frame: dict[int, dict[int, float]] = {}

    def _absorb(f_idx, obj_ids, mask_logits):
        masks_by_frame.setdefault(f_idx, {})
        for i, oid in enumerate(obj_ids):
            logit = mask_logits[i]
            if hasattr(logit, "cpu"):
                m = (logit > 0).cpu().numpy()
            else:
                m = (logit > 0)
            m = m.squeeze().astype(np.uint8)
            masks_by_frame[f_idx][int(oid)] = m
            scores_by_frame.setdefault(f_idx, {})[int(oid)] = float(m.sum())

    # Forward pass from anchor
    print(f"PROGRESS:sam2:0/{total}:Propagating forward from anchor frame {anchor_seq}...", flush=True)
    done = 0
    for f_idx, obj_ids, mask_logits in sam2_predictor.propagate_in_video(state):
        _absorb(f_idx, obj_ids, mask_logits)
        done += 1
        if done % 5 == 0 or done == 1:
            print(f"PROGRESS:sam2:{done}/{total}:forward f{f_idx}", flush=True)

    # Backward pass from anchor (if there are earlier frames)
    if anchor_seq > 0:
        print(f"PROGRESS:sam2:{done}/{total}:Propagating backward from anchor...", flush=True)
        try:
            for f_idx, obj_ids, mask_logits in sam2_predictor.propagate_in_video(
                state, reverse=True
            ):
                _absorb(f_idx, obj_ids, mask_logits)
                done += 1
                if done % 5 == 0:
                    print(f"PROGRESS:sam2:{done}/{total}:backward f{f_idx}", flush=True)
        except TypeError:
            # Older SAM 2 API without reverse kwarg — skip backward
            print("WARNING: SAM 2 predictor has no reverse= kwarg, backward propagation skipped",
                  file=sys.stderr)

    n_tracked_frames = len(masks_by_frame)
    print(f"PROGRESS:sam2:{total}/{total}:Tracked {n_tracked_frames}/{total} frames", flush=True)

    # Free SAM 2 + YOLO model memory before SAM 3D inference loop
    # (Keep YOLO alive — we need it for per-frame W4 bbox matching)
    del sam2_predictor
    torch.cuda.empty_cache()

    # ── Per-frame SAM 3D inference with masks ──
    instrument_fh = None
    if instrument_path:
        try:
            Path(instrument_path).parent.mkdir(parents=True, exist_ok=True)
            instrument_fh = open(instrument_path, "w")
        except Exception as e:
            print(f"WARNING: could not open instrument log: {e}", file=sys.stderr)

    PERSON_MESH_COLORS = [
        (0.0, 0.467, 0.8),
        (0.8, 0.333, 0.0),
        (0.482, 0.176, 0.545),
        (0.176, 0.545, 0.306),
        (0.545, 0.420, 0.176),
        (0.176, 0.420, 0.545),
    ]
    PERSON_BGR_COLORS = [
        (204, 119, 0), (0, 85, 204), (139, 45, 123),
        (78, 139, 45), (45, 107, 139), (139, 107, 45),
    ]

    frames_out: list[dict] = []
    swap_events: list[dict] = []
    lost_events: list[dict] = []

    # Track last-known obj_id → mask bbox for swap detector
    expected_assignment = {0: 0, 1: 1}

    # Per-frame artifact root: sibling to overlay_dir.
    # Layout:  <frames_root>/<nnnnn>/input.jpg | yolo_bboxes.jpg |
    #          mask_<pid>.png | mask_overlay.jpg | mesh_overlay.jpg | side_by_side.jpg
    frames_root = None
    if overlay_dir:
        frames_root = Path(overlay_dir).parent / "frames"
        frames_root.mkdir(parents=True, exist_ok=True)

    for i, fpath in enumerate(frame_paths):
        print(f"PROGRESS:sam3d:{i + 1}/{total}:SAM 3D frame {i + 1}/{total}", flush=True)

        img = cv2.imread(str(fpath))
        if img is None:
            print(f"WARNING: Could not read {fpath}", file=sys.stderr)
            continue
        h, w = img.shape[:2]

        parts = fpath.stem.split("_")
        ts = 0.0
        if len(parts) >= 3:
            try:
                ts = float(parts[2])
            except ValueError:
                pass

        # Fresh YOLO on this frame (for W4 bbox matching + W1 swap detector)
        yolo_res = yolo.predict(img, classes=[0], conf=0.3, iou=0.5, verbose=False)
        yolo_boxes = []
        if yolo_res and yolo_res[0].boxes is not None:
            yolo_boxes = yolo_res[0].boxes.xyxy.cpu().numpy().tolist()
        yolo_boxes = [b for b in yolo_boxes if (b[3] - b[1]) >= 80]

        # Collect per-person (bbox, mask) for this frame
        sam3d_bboxes = []
        sam3d_masks = []
        person_ids = []
        mask_scores = []

        frame_masks = masks_by_frame.get(i, {})
        for p_id in sorted(frame_masks.keys()):
            mask = frame_masks[p_id]
            area = int(mask.sum())
            if area < 800:
                lost_events.append({"frame": i, "obj_id": p_id, "reason": "mask_too_small", "area": area})
                continue

            ys, xs = np.where(mask > 0)
            if len(xs) == 0:
                lost_events.append({"frame": i, "obj_id": p_id, "reason": "empty_mask"})
                continue
            mask_bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))

            # W4: prefer YOLO-style bbox when available
            yolo_matched = _match_yolo_to_mask(np.array(yolo_boxes), mask_bbox, iou_min=0.3)
            if yolo_matched is not None:
                bbox_for_sam3d = yolo_matched
                bbox_src = "yolo"
            else:
                bbox_for_sam3d = _loose_dilate(mask_bbox, scale=1.25, img_w=w, img_h=h)
                bbox_src = "mask_dilated"

            sam3d_bboxes.append(bbox_for_sam3d)
            sam3d_masks.append(mask.astype(bool))
            person_ids.append(p_id)
            mask_scores.append({"area": area, "bbox_src": bbox_src})

        # W1 swap detector every K=10 frames (skipped if we lost persons)
        if i % 10 == 0 and len(person_ids) == 2 and len(yolo_boxes) >= 2:
            assignments = {}
            for p_id, mbbox in zip(person_ids, sam3d_bboxes):
                best = _match_yolo_to_mask(np.array(yolo_boxes), tuple(mbbox.tolist()), iou_min=0.3)
                if best is not None:
                    # Crude: identify yolo box by IoU rank (small N=2)
                    for yi, yb in enumerate(yolo_boxes):
                        if np.allclose(best, np.array(yb)):
                            assignments[p_id] = yi
                            break
            if (
                set(assignments.keys()) == {0, 1}
                and set(assignments.values()) == {0, 1}
                and assignments != expected_assignment
            ):
                swap_events.append({"frame": i, "from": expected_assignment, "to": assignments})
                expected_assignment = assignments

        persons_data = []
        overlay_img = img.copy() if overlay_dir and Renderer else None

        if sam3d_bboxes:
            try:
                outputs = estimator.process_one_image(
                    img,
                    bboxes=np.array(sam3d_bboxes, dtype=np.float32),
                    masks=np.stack(sam3d_masks) if sam3d_masks else None,
                    use_mask=True,
                    bbox_thr=0.0,
                )
            except Exception as e:
                print(f"WARNING: SAM 3D masked inference failed frame {i}: {e}", file=sys.stderr)
                outputs = []

            # Optional ablation: also run without masks
            outputs_nomask = []
            if ablation:
                try:
                    outputs_nomask = estimator.process_one_image(
                        img,
                        bboxes=np.array(sam3d_bboxes, dtype=np.float32),
                        bbox_thr=0.0,
                    )
                except Exception as e:
                    print(f"WARNING: SAM 3D unmasked inference failed frame {i}: {e}", file=sys.stderr)

            for pi, person in enumerate(outputs):
                p_id = person_ids[pi] if pi < len(person_ids) else pi
                cam_t = person.get("pred_cam_t")
                focal = person.get("focal_length")
                verts = person.get("pred_vertices")
                bbox = person.get("bbox")
                kpts_3d = person.get("pred_keypoints_3d")

                cam_t_list = cam_t.tolist() if hasattr(cam_t, "tolist") else list(cam_t) if cam_t is not None else [0, 0, 3]
                focal_val = float(focal) if focal is not None else 1200.0
                bbox_list = bbox.tolist() if hasattr(bbox, "tolist") else list(bbox) if bbox is not None else [0, 0, 0, 0]
                conf = float(person.get("confidence", 0.9))

                joints_3d = []
                if kpts_3d is not None:
                    kpts = np.array(kpts_3d) if not isinstance(kpts_3d, np.ndarray) else kpts_3d
                    joints_3d = kpts.tolist()

                person_record = {
                    "person_id": p_id,
                    "bbox": bbox_list,
                    "confidence": round(conf, 3),
                    "focal_length": round(focal_val, 2),
                    "cam_t": [round(float(v), 4) for v in cam_t_list],
                    "joint_positions": joints_3d,
                    "mask_score": mask_scores[pi] if pi < len(mask_scores) else None,
                }

                if ablation and pi < len(outputs_nomask):
                    nm_kpts = outputs_nomask[pi].get("pred_keypoints_3d")
                    if nm_kpts is not None:
                        nm = np.array(nm_kpts) if not isinstance(nm_kpts, np.ndarray) else nm_kpts
                        person_record["joint_positions_nomask"] = nm.tolist()

                persons_data.append(person_record)

                if overlay_img is not None and verts is not None and Renderer is not None:
                    mesh_color = PERSON_MESH_COLORS[p_id % len(PERSON_MESH_COLORS)]
                    try:
                        renderer = Renderer(focal_length=focal_val, faces=estimator.faces)
                        overlay_float = renderer(
                            verts if isinstance(verts, np.ndarray) else np.array(verts),
                            cam_t if isinstance(cam_t, np.ndarray) else np.array(cam_t_list),
                            overlay_img,
                            mesh_base_color=mesh_color,
                            scene_bg_color=(1, 1, 1),
                        )
                        overlay_img = (overlay_float * 255).astype(np.uint8)
                    except Exception as e:
                        print(f"WARNING: Render failed p{p_id} f{i}: {e}", file=sys.stderr)

                if overlay_img is not None and bbox_list[2] > bbox_list[0]:
                    bgr = PERSON_BGR_COLORS[p_id % len(PERSON_BGR_COLORS)]
                    bx1, by1, bx2 = int(bbox_list[0]), int(bbox_list[1]), int(bbox_list[2])
                    label = f"P{p_id}"
                    lx = (bx1 + bx2) // 2 - 10
                    ly = max(20, by1 - 6)
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                    cv2.rectangle(overlay_img, (lx - 2, ly - th - 4), (lx + tw + 4, ly + 2), bgr, -1)
                    cv2.putText(overlay_img, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # ── Write per-frame pipeline-stage artifacts (Flow-B-style gallery) ──
        frame_art_paths: dict[str, str] = {}
        if frames_root is not None:
            fdir = frames_root / f"{i:05d}"
            fdir.mkdir(exist_ok=True)

            # 1) raw input
            input_path = fdir / "input.jpg"
            cv2.imwrite(str(input_path), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frame_art_paths["input"] = f"frames/{i:05d}/input.jpg"

            # 2) YOLO bboxes overlaid on input (after W4 matching)
            bboxes_with_ids = list(zip(person_ids, [b.tolist() for b in sam3d_bboxes]))
            yolo_img = _draw_bboxes_frame(img, bboxes_with_ids)
            cv2.imwrite(str(fdir / "yolo_bboxes.jpg"), yolo_img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frame_art_paths["yolo"] = f"frames/{i:05d}/yolo_bboxes.jpg"

            # 3) per-person masks + combined mask overlay
            masks_with_ids = list(zip(person_ids, sam3d_masks))
            for p_id, mask in masks_with_ids:
                cv2.imwrite(
                    str(fdir / f"mask_{p_id}.png"),
                    (mask.astype(np.uint8) * 255),
                )
                frame_art_paths[f"mask_{p_id}"] = f"frames/{i:05d}/mask_{p_id}.png"
            mask_overlay = _compose_mask_overlay(img, masks_with_ids)
            cv2.imwrite(str(fdir / "mask_overlay.jpg"), mask_overlay, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frame_art_paths["mask_overlay"] = f"frames/{i:05d}/mask_overlay.jpg"

            # 4) mesh overlay (same image that lands in the video) — saved per frame so
            #    the UI can scrub even without decoding the mp4
            if overlay_img is not None:
                cv2.imwrite(str(fdir / "mesh_overlay.jpg"), overlay_img, [cv2.IMWRITE_JPEG_QUALITY, 85])
                frame_art_paths["mesh"] = f"frames/{i:05d}/mesh_overlay.jpg"

            # 5) side-by-side: INPUT | MASK OVERLAY | MESH OVERLAY
            try:
                strip_input = _label_strip(img, f"INPUT f={i}")
                strip_mask = _label_strip(mask_overlay, f"SAM 2 MASKS ({len(masks_with_ids)} persons)")
                strip_mesh = _label_strip(
                    overlay_img if overlay_img is not None else img,
                    f"SAM 3D MESH ({len(persons_data)} persons)",
                )
                sbs = np.hstack([strip_input, strip_mask, strip_mesh])
                cv2.imwrite(str(fdir / "side_by_side.jpg"), sbs, [cv2.IMWRITE_JPEG_QUALITY, 82])
                frame_art_paths["side_by_side"] = f"frames/{i:05d}/side_by_side.jpg"
            except Exception as e:
                print(f"WARNING: side-by-side failed f{i}: {e}", file=sys.stderr)

        frames_out.append({
            "frame_index": i,
            "frame_idx": int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else i,
            "timestamp_s": ts,
            "img_w": w,
            "img_h": h,
            "persons": persons_data,
            "artifacts": frame_art_paths,
        })

        if instrument_fh is not None:
            instrument_fh.write(json.dumps({
                "frame_index": i,
                "img_w": w,
                "img_h": h,
                "sam2_tracked_persons": len(frame_masks),
                "meshes_returned": len(persons_data),
                "yolo_boxes": len(yolo_boxes),
                "mask_scores": mask_scores,
                "joint_format": "mhr70",
                "pipeline": "sam2_video+sam3d_masked",
            }) + "\n")
            instrument_fh.flush()

        if overlay_img is not None:
            cv2.imwrite(
                os.path.join(overlay_dir, f"frame_{i:05d}.jpg"),
                overlay_img, [cv2.IMWRITE_JPEG_QUALITY, 92],
            )

    # Assemble overlay video
    overlay_mp4 = None
    if overlay_dir and len(os.listdir(overlay_dir)) > 0:
        overlay_mp4 = str(Path(overlay_dir).parent / "overlay.mp4")
        playback_fps = max(2.0, min(fps, 8.0))
        print(f"PROGRESS:sam3d:{total}/{total}:Assembling overlay video...", flush=True)
        ff = subprocess.run(
            [
                "ffmpeg", "-y", "-framerate", str(playback_fps),
                "-i", f"{overlay_dir}/frame_%05d.jpg",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-crf", "23", "-preset", "fast",
                overlay_mp4,
            ],
            capture_output=True, text=True, timeout=120,
        )
        if ff.returncode != 0:
            print(f"WARNING: ffmpeg failed: {ff.stderr[:300]}", file=sys.stderr)
            overlay_mp4 = None

    if instrument_fh is not None:
        instrument_fh.close()

    return {
        "model_name": "sam3d_body+sam2_video",
        "frames": frames_out,
        "has_overlay_video": overlay_mp4 is not None,
        "fps": fps,
        "joint_format": "mhr70",
        "tracker_health": {
            "frames_tracked": n_tracked_frames,
            "frames_total": total,
            "swap_events": swap_events,
            "lost_events": lost_events,
        },
        "ablation": ablation,
    }


def main():
    parser = argparse.ArgumentParser(description="SAM 3D-Body inference + render")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--overlay-dir", default=None)
    parser.add_argument("--bboxes-file", default=None,
                        help="[legacy] Static bboxes applied to all frames, no masks")
    parser.add_argument("--anchor-bboxes-file", default=None,
                        help="[merged flow] 2 user-picked bboxes at anchor frame; "
                             "triggers SAM 2 video propagation + mask-conditioned SAM 3D")
    parser.add_argument("--anchor-frame-seq", type=int, default=0,
                        help="Sequence index (in extracted frames dir) where user picked bboxes")
    parser.add_argument("--use-sam2-video", action="store_true",
                        help="Enable SAM 2 video predictor + mask-conditioned SAM 3D")
    parser.add_argument("--ablation", action="store_true",
                        help="Also run SAM 3D without masks; log Δ-joints (doubles GPU cost)")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument(
        "--instrument-file", default=None,
        help="Path to JSONL file for per-frame detection/mesh instrumentation.",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.is_dir():
        print(f"ERROR: Input directory not found: {input_dir}", file=sys.stderr)
        sys.exit(1)

    frame_paths = sorted(input_dir.glob("*.jpg"))
    if not frame_paths:
        print(f"ERROR: No JPEG frames found in {input_dir}", file=sys.stderr)
        sys.exit(1)

    anchor_bboxes = None
    if args.anchor_bboxes_file and os.path.isfile(args.anchor_bboxes_file):
        with open(args.anchor_bboxes_file) as f:
            anchor_bboxes = json.load(f)

    use_sam2_path = args.use_sam2_video and anchor_bboxes and len(anchor_bboxes) > 0

    if use_sam2_path:
        print(f"Found {len(frame_paths)} frames, anchor_bboxes={len(anchor_bboxes)}, "
              f"anchor_frame_seq={args.anchor_frame_seq}, ablation={args.ablation}")
        result = _run_sam2_video_pipeline(
            frame_paths=frame_paths,
            anchor_bboxes=anchor_bboxes,
            anchor_frame_seq=args.anchor_frame_seq,
            overlay_dir=args.overlay_dir,
            fps=args.fps,
            instrument_path=args.instrument_file,
            ablation=args.ablation,
        )
    else:
        bboxes = None
        if args.bboxes_file and os.path.isfile(args.bboxes_file):
            with open(args.bboxes_file) as f:
                bboxes = json.load(f)
        print(f"Found {len(frame_paths)} frames, bboxes={'yes' if bboxes else 'none'} [legacy path]")
        result = _run_pipeline(
            frame_paths, bboxes, args.overlay_dir, args.fps,
            instrument_path=args.instrument_file,
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    print("DONE")


if __name__ == "__main__":
    main()
