"""Minimal ACL soccer pilot runner for short curated windows.

This script is intentionally narrow:
- one manually seeded athlete per clip
- one short dense window per clip
- shared biomechanics and risk logic
- concise outputs for a professor-facing pilot memo

It is designed to be import-light so the pure helper logic can be unit-tested
without loading the full SAM 3D Body model.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import socket
import sys
from pathlib import Path
from typing import Any


THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent

if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


REQUIRED_MANIFEST_KEYS = {
    "name",
    "video_path",
    "context_start_frame",
    "context_end_frame",
    "seed_frame",
    "start_frame",
    "end_frame",
    "injured_side",
    "view_type",
    "phase_anchor",
    "initial_bbox",
    "scenario_tag",
    "expected_outcome",
    "failure_risk",
    "notes",
}

REQUIRED_REVIEW_KEYS = {
    "name",
    "primary_reviewer",
    "secondary_reviewer",
    "seed_confirms_target_athlete",
    "identity_checks",
    "injured_side_consensus",
    "view_consensus",
    "phase_consensus",
    "usable_for_metrics",
    "notes",
}

VIEW_TYPES = {"live", "replay", "unclear"}
EXPECTED_OUTCOMES = {"usable", "limited", "poor"}
METRIC_KEYS = (
    "knee_valgus_l",
    "knee_valgus_r",
    "knee_flexion_l",
    "knee_flexion_r",
    "hip_flexion_l",
    "hip_flexion_r",
    "trunk_lateral_flexion",
)


def validate_manifest_item(item: dict[str, Any]) -> dict[str, Any]:
    missing = REQUIRED_MANIFEST_KEYS - set(item)
    if missing:
        raise ValueError(f"Manifest item missing keys: {sorted(missing)}")

    normalized = dict(item)
    int_keys = (
        "context_start_frame",
        "context_end_frame",
        "seed_frame",
        "start_frame",
        "end_frame",
    )
    for key in int_keys:
        normalized[key] = int(normalized[key])

    if normalized["context_start_frame"] > normalized["start_frame"]:
        raise ValueError("context_start_frame must be <= start_frame")
    if normalized["context_end_frame"] < normalized["end_frame"]:
        raise ValueError("context_end_frame must be >= end_frame")
    if normalized["start_frame"] >= normalized["end_frame"]:
        raise ValueError("end_frame must be greater than start_frame")
    if not (normalized["start_frame"] <= normalized["seed_frame"] <= normalized["end_frame"]):
        raise ValueError("seed_frame must be inside the dense window")
    if normalized["seed_frame"] != normalized["start_frame"]:
        raise ValueError("seed_frame must equal start_frame for this pilot")

    bbox = normalized["initial_bbox"]
    if not isinstance(bbox, list) or len(bbox) != 4:
        raise ValueError("initial_bbox must be a list of 4 numbers")
    normalized["initial_bbox"] = [float(value) for value in bbox]

    if normalized["view_type"] not in VIEW_TYPES:
        raise ValueError(f"view_type must be one of {sorted(VIEW_TYPES)}")
    if normalized["expected_outcome"] not in EXPECTED_OUTCOMES:
        raise ValueError(f"expected_outcome must be one of {sorted(EXPECTED_OUTCOMES)}")
    if normalized["injured_side"] not in {"left", "right", "unknown"}:
        raise ValueError("injured_side must be left, right, or unknown")
    if not str(normalized["phase_anchor"]).strip():
        raise ValueError("phase_anchor must be non-empty")

    return normalized


def validate_review_item(item: dict[str, Any]) -> dict[str, Any]:
    missing = REQUIRED_REVIEW_KEYS - set(item)
    if missing:
        raise ValueError(f"Review item missing keys: {sorted(missing)}")

    checks = item["identity_checks"]
    for key in ("seed_frame", "mid_frame", "last_frame"):
        if key not in checks:
            raise ValueError(f"identity_checks missing {key}")

    post_overlap_checks = checks.get("post_overlap_checks", [])
    if not isinstance(post_overlap_checks, list):
        raise ValueError("post_overlap_checks must be a list")

    return dict(item)


def load_manifest(path: str) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError("Manifest file must contain a JSON list")
    return [validate_manifest_item(item) for item in payload]


def load_review_map(path: str) -> dict[str, dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError("Review file must contain a JSON list")
    items = [validate_review_item(item) for item in payload]
    return {item["name"]: item for item in items}


def box_area(box: list[float] | tuple[float, float, float, float]) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def box_iou(
    box_a: list[float] | tuple[float, float, float, float],
    box_b: list[float] | tuple[float, float, float, float],
) -> float:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = box_area(box_a) + box_area(box_b) - intersection
    return 0.0 if union <= 0.0 else intersection / union


def clamp_box(box: list[float], width: int, height: int) -> list[float]:
    x1 = min(max(float(box[0]), 0.0), width - 1.0)
    y1 = min(max(float(box[1]), 0.0), height - 1.0)
    x2 = min(max(float(box[2]), x1 + 1.0), float(width))
    y2 = min(max(float(box[3]), y1 + 1.0), float(height))
    return [x1, y1, x2, y2]


def expand_box(box: list[float], width: int, height: int, scale: float = 1.1) -> list[float]:
    cx = (float(box[0]) + float(box[2])) / 2.0
    cy = (float(box[1]) + float(box[3])) / 2.0
    bw = (float(box[2]) - float(box[0])) * scale
    bh = (float(box[3]) - float(box[1])) * scale
    return clamp_box([cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0], width, height)


def track_box(
    previous_box: list[float],
    candidate_boxes: list[list[float]],
    width: int,
    height: int,
    min_iou: float = 0.5,
) -> tuple[list[float], bool]:
    if not candidate_boxes:
        return list(previous_box), False

    scored = [(box_iou(previous_box, candidate), candidate) for candidate in candidate_boxes]
    scored.sort(key=lambda item: item[0], reverse=True)
    best_iou, best_box = scored[0]
    if best_iou < min_iou:
        return list(previous_box), False
    return expand_box(list(best_box), width=width, height=height), True


def is_metrics_frame_valid(metrics: dict[str, float]) -> bool:
    try:
        values = [float(metrics[key]) for key in METRIC_KEYS]
    except (KeyError, TypeError, ValueError):
        return False

    if any(not math.isfinite(value) for value in values):
        return False
    if all(abs(value) < 1e-6 for value in values):
        return False
    return True


def _side_risk_score(metrics: dict[str, float], side: str) -> int:
    peak_valgus = float(metrics[f"knee_valgus_{side}"])
    min_flexion = float(metrics[f"knee_flexion_{side}"])
    score = 0
    if peak_valgus > 12.0:
        score += 1
    if min_flexion < 30.0:
        score += 1
    return score


def frame_risk_score(metrics: dict[str, float], injured_side: str = "unknown") -> int:
    if injured_side == "left":
        return _side_risk_score(metrics, "l")
    if injured_side == "right":
        return _side_risk_score(metrics, "r")
    return max(_side_risk_score(metrics, "l"), _side_risk_score(metrics, "r"))


def has_neighbor_support(
    frames: list[dict[str, Any]],
    index: int,
    injured_side: str = "unknown",
) -> bool:
    current_score = frame_risk_score(frames[index]["metrics"], injured_side=injured_side)
    if current_score == 0:
        return False
    for neighbor in (index - 1, index + 1):
        if 0 <= neighbor < len(frames):
            frame_gap = abs(int(frames[neighbor]["frame_seq"]) - int(frames[index]["frame_seq"]))
            if frame_gap == 1 and frame_risk_score(
                frames[neighbor]["metrics"],
                injured_side=injured_side,
            ) > 0:
                return True
    return False


def _metric_value_for_side(metrics: dict[str, float], base_name: str, injured_side: str) -> float:
    if injured_side == "left":
        return float(metrics[f"{base_name}_l"])
    if injured_side == "right":
        return float(metrics[f"{base_name}_r"])
    if base_name == "knee_valgus":
        return max(float(metrics["knee_valgus_l"]), float(metrics["knee_valgus_r"]))
    if base_name == "knee_flexion":
        return min(float(metrics["knee_flexion_l"]), float(metrics["knee_flexion_r"]))
    raise ValueError(f"Unsupported base_name: {base_name}")


def review_consensus_matches(window: dict[str, Any], review: dict[str, Any]) -> bool:
    return (
        review.get("injured_side_consensus") == window.get("injured_side")
        and review.get("view_consensus") == window.get("view_type")
        and review.get("phase_consensus") == window.get("phase_anchor")
    )


def select_candidate_frame(
    frames: list[dict[str, Any]],
    events: list[dict[str, Any]] | None = None,
    injured_side: str = "unknown",
) -> int | None:
    valid_frames = [frame for frame in frames if is_metrics_frame_valid(frame["metrics"])]
    if not valid_frames:
        return None

    severity_scores = {"high": 3, "medium": 2, "low": 1}
    event_scores: dict[int, int] = {}
    for event in events or []:
        frame_seq = int(event["frame_seq"])
        event_scores[frame_seq] = event_scores.get(frame_seq, 0) + severity_scores.get(
            event.get("severity", ""),
            0,
        )

    def ranking(index: int) -> tuple[int, int, int, float, float]:
        frame = valid_frames[index]
        metrics = frame["metrics"]
        support = 1 if has_neighbor_support(valid_frames, index, injured_side=injured_side) else 0
        score = frame_risk_score(metrics, injured_side=injured_side)
        peak_valgus = _metric_value_for_side(metrics, "knee_valgus", injured_side)
        min_flexion = _metric_value_for_side(metrics, "knee_flexion", injured_side)
        return (
            support,
            event_scores.get(frame["frame_seq"], 0),
            score,
            peak_valgus,
            -frame["frame_seq"],
        )

    best_index = max(range(len(valid_frames)), key=ranking)
    return int(valid_frames[best_index]["frame_seq"])


def load_shared_modules(allow_repo_fallback: bool = False):
    try:
        from biomechanics import compute_joint_angles  # type: ignore
        from risk_detector import detect_risks  # type: ignore

        return compute_joint_angles, detect_risks
    except ImportError as error:
        if not allow_repo_fallback:
            raise RuntimeError(
                "Missing local pilot bundle modules biomechanics.py and risk_detector.py. "
                "Use --allow_repo_fallback only for local development."
            ) from error
        from backend.services.biomechanics import compute_joint_angles
        from backend.services.risk_detector import detect_risks

        return compute_joint_angles, detect_risks


def build_estimator(args):
    import torch
    from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body
    from tools.build_detector import HumanDetector
    from tools.build_fov_estimator import FOVEstimator

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this pilot run")

    device = torch.device(args.device)
    model, model_cfg = load_sam_3d_body(
        args.checkpoint_path,
        device=device,
        mhr_path=args.mhr_path,
    )

    human_detector = HumanDetector(
        name=args.detector_name,
        device=device,
        path=args.detector_path,
    )
    fov_estimator = FOVEstimator(
        name=args.fov_name,
        device=device,
        path=args.fov_path,
    )

    estimator = SAM3DBodyEstimator(
        sam_3d_body_model=model,
        model_cfg=model_cfg,
        human_detector=human_detector,
        human_segmentor=None,
        fov_estimator=fov_estimator,
    )
    return estimator


def project_vertices_2d(
    vertices: list | Any,
    cam_t: list | Any,
    focal_length: float,
    img_w: int,
    img_h: int,
) -> list[list[float]]:
    """Project 3D SMPL vertices to 2D pixel coordinates.

    Matches the pyrender Renderer conventions:
      1. 180° rotation around X-axis: (x, y, z) → (x, -y, -z)
      2. Camera translation with cam_t[0] negated
      3. OpenGL projection (camera looks down -Z)

    The combined formula for each vertex v with camera translation cam_t:
      depth = v.z + cam_t.z         (after rotation cancellation)
      px = f * (v.x + cam_t.x) / depth + cx
      py = f * (-v.y - cam_t.y) / depth + cy   (Y negated by 180° X-rot)
    """
    cx, cy = img_w / 2.0, img_h / 2.0
    if hasattr(vertices, "tolist"):
        vertices = vertices.tolist()
    if hasattr(cam_t, "tolist"):
        cam_t = cam_t.tolist()
    tx, ty, tz = float(cam_t[0]), float(cam_t[1]), float(cam_t[2])
    projected: list[list[float]] = []
    for v in vertices:
        z = v[2] + tz
        if z < 0.01:
            z = 0.01
        px = focal_length * (v[0] + tx) / z + cx
        py = focal_length * (-v[1] - ty) / z + cy
        projected.append([round(px, 1), round(py, 1)])
    return projected


def save_clip_viewer_data(
    clip_output_dir: Path,
    result: dict[str, Any],
    timeline: list[dict[str, Any]],
    events: list[dict[str, Any]],
    frame_outputs: dict[int, dict[str, Any]],
    faces: Any,
) -> None:
    """Write JSON artefacts consumed by the /acl-pilot backend routes and viewer."""
    import json as _json

    run_data = {
        **result,
        "timeline": timeline,
        "risk_events": [dict(e) for e in events],
        "has_rendered_video": (clip_output_dir / "rendered_video.mp4").exists(),
    }
    for k, v in run_data.items():
        if hasattr(v, "tolist"):
            run_data[k] = v.tolist()

    (clip_output_dir / "run_data.json").write_text(
        _json.dumps(run_data, default=str), encoding="utf-8"
    )

    if not frame_outputs:
        return

    faces_list: list = faces.tolist() if hasattr(faces, "tolist") else list(faces)
    (clip_output_dir / "faces.json").write_text(_json.dumps(faces_list), encoding="utf-8")

    mesh_dir = clip_output_dir / "mesh"
    mesh_dir.mkdir(exist_ok=True)

    for frame_idx, frame_data in frame_outputs.items():
        output = frame_data["output"]
        frame_bgr = frame_data["frame_bgr"]
        h, w = frame_bgr.shape[:2]
        verts = output.get("pred_vertices", [])
        cam_t = output.get("pred_cam_t", [0, 0, 3])
        focal = float(output.get("focal_length", 1200.0))
        try:
            verts_2d = project_vertices_2d(verts, cam_t, focal, w, h)
            mesh_frame = {
                "frame_seq": int(frame_idx),
                "img_w": w,
                "img_h": h,
                "vertices_2d": verts_2d,
            }
            (mesh_dir / f"frame_{frame_idx}.json").write_text(
                _json.dumps(mesh_frame), encoding="utf-8"
            )
        except Exception as exc:
            print(f"[pilot] mesh projection failed frame {frame_idx}: {exc}")


def read_frame_at(video_path: str, frame_idx: int):
    import cv2

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    return frame


def build_contact_window_strip(
    video_path: str,
    frame_indices: list[int],
    tracked_boxes: dict[int, list[float]],
    candidate_frame: int | None,
):
    import cv2
    import numpy as np

    panels = []
    for frame_idx in frame_indices:
        frame = read_frame_at(video_path, frame_idx)
        if frame is None:
            continue
        bbox = tracked_boxes.get(frame_idx)
        if bbox:
            cv2.rectangle(
                frame,
                (int(bbox[0]), int(bbox[1])),
                (int(bbox[2]), int(bbox[3])),
                (0, 255, 0),
                2,
            )
        label = f"F{frame_idx}"
        if candidate_frame == frame_idx:
            label += " candidate"
        cv2.putText(frame, label, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        panels.append(cv2.resize(frame, (320, 180)))

    if not panels:
        return None
    return np.concatenate(panels, axis=1)


LIGHT_BLUE = (0.65098039, 0.74117647, 0.85882353)


def render_frame_quad_view(frame_bgr, output, faces):
    """Render the canonical SAM3D 4-panel view for one frame:
       Original  |  Mesh Overlay  |  Front View (white bg)  |  Side View (white bg)

    Matches what demo.py / visualize_sample produce so results look identical
    to the SAM3D official demos.
    """
    import numpy as np
    from sam_3d_body.visualization.renderer import Renderer

    renderer = Renderer(focal_length=output["focal_length"], faces=faces)
    verts = output["pred_vertices"]
    cam_t = output["pred_cam_t"]
    white = np.ones_like(frame_bgr) * 255

    overlay = (
        renderer(verts, cam_t, frame_bgr.copy(), mesh_base_color=LIGHT_BLUE, scene_bg_color=(1, 1, 1)) * 255
    ).astype(np.uint8)
    front = (
        renderer(verts, cam_t, white, mesh_base_color=LIGHT_BLUE, scene_bg_color=(1, 1, 1)) * 255
    ).astype(np.uint8)
    side = (
        renderer(verts, cam_t, white.copy(), mesh_base_color=LIGHT_BLUE, scene_bg_color=(1, 1, 1), side_view=True) * 255
    ).astype(np.uint8)

    return np.concatenate([frame_bgr.copy(), overlay, front, side], axis=1)


def save_rendered_video(
    rendered_frames: list[tuple[int, Any]],
    out_path: Path,
    source_fps: float = 30.0,
    playback_fps: float = 8.0,
) -> None:
    """Write a rendered quad-view video from a list of (frame_idx, quad_bgr) pairs.

    Uses a slow playback_fps (default 8 fps) so the dense window (10–30 frames)
    is long enough to actually observe in the viewer.
    """
    import cv2
    import numpy as np  # noqa: F401  (needed for .astype on numpy arrays)

    if not rendered_frames:
        return

    h, w = rendered_frames[0][1].shape[:2]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, playback_fps, (w, h))
    for _, quad_bgr in sorted(rendered_frames, key=lambda x: x[0]):
        writer.write(quad_bgr.astype(np.uint8))
    writer.release()
    print(f"[pilot] rendered video → {out_path}  ({len(rendered_frames)} frames @ {playback_fps}fps)")


def render_candidate_frame(frame_bgr, output, faces, header: str):
    import cv2
    from tools.vis_utils import visualize_sample

    panel = visualize_sample(frame_bgr, [output], faces)[0].astype("uint8")
    cv2.putText(panel, header, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return panel


def manual_review_passes(review: dict[str, Any]) -> bool:
    if not review["seed_confirms_target_athlete"]:
        return False
    if not review["usable_for_metrics"]:
        return False

    checks = review["identity_checks"]
    required_checks = [checks.get("seed_frame"), checks.get("mid_frame"), checks.get("last_frame")]
    if not all(required_checks):
        return False
    if any(value is False for value in checks.get("post_overlap_checks", [])):
        return False
    return True


def summarize_fit_quality(
    window: dict[str, Any],
    review: dict[str, Any],
    valid_frame_count: int,
    expected_frames: int,
    failure_reasons: set[str],
) -> str:
    if expected_frames <= 0:
        return "poor"
    if not manual_review_passes(review):
        return "poor"
    if not review_consensus_matches(window, review):
        failure_reasons.add("review_consensus_mismatch")
        return "poor"

    coverage = valid_frame_count / expected_frames
    if coverage >= 0.8 and not failure_reasons:
        return "usable"
    if coverage >= 0.5:
        return "limited"
    return "poor"


def peak_valgus(records: list[dict[str, Any]], injured_side: str) -> float | None:
    if not records:
        return None
    return max(
        _metric_value_for_side(record["metrics"], "knee_valgus", injured_side)
        for record in records
    )


def minimum_flexion(records: list[dict[str, Any]], injured_side: str) -> float | None:
    if not records:
        return None
    return min(
        _metric_value_for_side(record["metrics"], "knee_flexion", injured_side)
        for record in records
    )


def format_angle(value: float | None) -> str:
    if value is None:
        return "n/a"
    return str(int(round(value / 5.0) * 5))


def generate_takeaway(result: dict[str, Any]) -> str:
    fit_quality = result["fit_quality"]
    if fit_quality == "poor":
        return "Window was not reliable enough for quantitative interpretation."
    if result["candidate_frame"] is None:
        return "Window was partially usable, but no defensible candidate frame survived the trust gates."
    if result["view_type"] != "live":
        return "Window was only suitable for qualitative mechanism review; numeric interpretation is lower confidence."

    risk_events = int(result["risk_event_count"])
    peak = result["peak_knee_valgus"]
    minimum = result["min_knee_flexion"]
    if peak is not None and minimum is not None and peak > 12.0 and minimum < 30.0:
        return (
            "Candidate frame is pattern-consistent with published ACL video-analysis literature: "
            "elevated valgus with shallow knee flexion."
        )
    if risk_events:
        return "Candidate frame shows at least one heuristic risk flag, but not a combined pattern."
    return "Clip was usable for review, but no strong ACL-risk pattern emerged in the dense window."


def process_clip(
    window: dict[str, Any],
    review: dict[str, Any],
    estimator,
    output_root: str,
    min_iou: float,
    allow_repo_fallback: bool,
):
    import cv2
    import numpy as np
    import torch

    compute_joint_angles, detect_risks = load_shared_modules(allow_repo_fallback=allow_repo_fallback)

    clip_output_dir = Path(output_root) / window["name"]
    clip_output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(window["video_path"])
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {window['video_path']}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    valid_records: list[dict[str, Any]] = []
    tracked_boxes: dict[int, list[float]] = {}
    frame_outputs: dict[int, dict[str, Any]] = {}
    rendered_quads: list[tuple[int, Any]] = []
    failure_reasons: set[str] = set()
    previous_box: list[float] | None = None

    dense_start = window["start_frame"]
    dense_end = window["end_frame"]
    seed_frame = window["seed_frame"]
    expected_frames = max(1, dense_end - seed_frame + 1)

    for frame_idx in range(dense_start, dense_end + 1):
        frame = read_frame_at(window["video_path"], frame_idx)
        if frame is None:
            failure_reasons.add("frame_read_failed")
            continue

        height, width = frame.shape[:2]
        if frame_idx < seed_frame:
            continue

        if frame_idx == seed_frame:
            current_box = clamp_box(window["initial_bbox"], width=width, height=height)
        else:
            if estimator.detector is None:
                failure_reasons.add("detector_missing")
                break
            candidate_boxes = estimator.detector.run_human_detection(
                frame,
                det_cat_id=0,
                bbox_thr=0.5,
                nms_thr=0.3,
                default_to_full_image=False,
            )
            box_list = [list(candidate) for candidate in candidate_boxes.tolist()] if len(candidate_boxes) else []
            current_box, matched = track_box(
                previous_box or window["initial_bbox"],
                box_list,
                width=width,
                height=height,
                min_iou=min_iou,
            )
            if not matched:
                failure_reasons.add("track_lost")
                previous_box = current_box
                tracked_boxes[frame_idx] = current_box
                continue

        tracked_boxes[frame_idx] = current_box
        previous_box = current_box

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        outputs = estimator.process_one_image(
            frame_rgb,
            bboxes=torch.tensor(current_box, dtype=torch.float32).reshape(1, 4).numpy(),
        )
        if not outputs:
            failure_reasons.add("no_output")
            continue

        output = outputs[0]
        metrics = compute_joint_angles(output["pred_joint_coords"])
        if not is_metrics_frame_valid(metrics):
            failure_reasons.add("invalid_metrics")
            continue

        frame_outputs[frame_idx] = {
            "frame_bgr": frame,
            "output": output,
        }

        # Render the SAM3D 4-panel view (original | mesh overlay | front | side)
        try:
            quad = render_frame_quad_view(frame, output, estimator.faces)
            rendered_quads.append((frame_idx, quad))
        except Exception as exc:
            print(f"[pilot] quad render skipped for frame {frame_idx}: {exc}")

        valid_records.append(
            {
                "frame_seq": frame_idx,
                "timestamp_s": frame_idx / fps,
                "metrics": metrics,
            }
        )

    fit_quality = summarize_fit_quality(
        window=window,
        review=review,
        valid_frame_count=len(valid_records),
        expected_frames=expected_frames,
        failure_reasons=failure_reasons,
    )

    timeline = [
        {
            "frame_seq": record["frame_seq"],
            "timestamp_s": round(record["timestamp_s"], 4),
            **record["metrics"],
        }
        for record in valid_records
    ]
    events = detect_risks(timeline, person_id=0) if fit_quality != "poor" and timeline else []
    candidate_frame = select_candidate_frame(
        valid_records,
        events=events,
        injured_side=window["injured_side"],
    )

    if candidate_frame is None:
        failure_reasons.add("no_candidate_frame")

    peak = peak_valgus(valid_records, injured_side=window["injured_side"])
    minimum = minimum_flexion(valid_records, injured_side=window["injured_side"])

    result = {
        "clip": window["name"],
        "scenario_tag": window["scenario_tag"],
        "window_frames": f"{window['start_frame']}:{window['end_frame']}",
        "fit_quality": fit_quality,
        "failure_reason": ",".join(sorted(failure_reasons)) if failure_reasons else "",
        "candidate_frame": candidate_frame,
        "peak_knee_valgus": peak,
        "min_knee_flexion": minimum,
        "risk_event_count": len(events),
        "view_type": window["view_type"],
        "expected_outcome": window["expected_outcome"],
        "local_video_path": window.get("local_video_path", ""),
    }
    result["takeaway"] = generate_takeaway(result)

    if candidate_frame is not None and candidate_frame in frame_outputs:
        header = (
            f"{window['name']} | F{candidate_frame} | "
            f"valgus {format_angle(peak)} deg | flexion {format_angle(minimum)} deg"
        )
        panel = render_candidate_frame(
            frame_outputs[candidate_frame]["frame_bgr"],
            frame_outputs[candidate_frame]["output"],
            estimator.faces,
            header=header,
        )
        cv2.imwrite(str(clip_output_dir / "candidate_frame.jpg"), panel)

        candidate_index = [record["frame_seq"] for record in valid_records].index(candidate_frame)
        frame_seq_values = [record["frame_seq"] for record in valid_records]
        strip_indices = [
            frame_seq_values[max(0, candidate_index - 1)],
            frame_seq_values[candidate_index],
            frame_seq_values[min(len(frame_seq_values) - 1, candidate_index + 1)],
        ]
        strip = build_contact_window_strip(
            window["video_path"],
            frame_indices=strip_indices,
            tracked_boxes=tracked_boxes,
            candidate_frame=candidate_frame,
        )
        if strip is not None:
            cv2.imwrite(str(clip_output_dir / "contact_window_strip.jpg"), strip)

    # Slow-playback rendered video (8 fps lets the dense window run ~2-4s in the viewer)
    if rendered_quads:
        save_rendered_video(
            rendered_quads,
            out_path=clip_output_dir / "rendered_video.mp4",
            source_fps=fps,
            playback_fps=8.0,
        )

    save_clip_viewer_data(
        clip_output_dir=clip_output_dir,
        result=result,
        timeline=timeline,
        events=events,
        frame_outputs=frame_outputs,
        faces=estimator.faces,
    )

    return result


def write_summary_csv(results: list[dict[str, Any]], output_dir: str) -> Path:
    path = Path(output_dir) / "summary.csv"
    fieldnames = [
        "clip",
        "scenario_tag",
        "window_frames",
        "fit_quality",
        "failure_reason",
        "candidate_frame",
        "peak_knee_valgus",
        "min_knee_flexion",
        "risk_event_count",
        "takeaway",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "clip": result["clip"],
                    "scenario_tag": result["scenario_tag"],
                    "window_frames": result["window_frames"],
                    "fit_quality": result["fit_quality"],
                    "failure_reason": result["failure_reason"],
                    "candidate_frame": result["candidate_frame"],
                    "peak_knee_valgus": "" if result["peak_knee_valgus"] is None else round(result["peak_knee_valgus"], 2),
                    "min_knee_flexion": "" if result["min_knee_flexion"] is None else round(result["min_knee_flexion"], 2),
                    "risk_event_count": result["risk_event_count"],
                    "takeaway": result["takeaway"],
                }
            )
    return path


def write_professor_update(results: list[dict[str, Any]], output_dir: str) -> Path:
    path = Path(output_dir) / "professor_update.md"
    usable = [result for result in results if result["fit_quality"] == "usable"]
    poor = [result for result in results if result["fit_quality"] == "poor"]
    limited = [result for result in results if result["fit_quality"] == "limited"]

    usable_live = [
        result
        for result in usable
        if result["view_type"] == "live" and result["candidate_frame"] is not None
    ]
    best_case = usable_live[0] if usable_live else (usable[0] if usable else (limited[0] if limited else results[0]))
    failure_case = poor[0] if poor else (limited[-1] if limited else results[-1])

    lines = [
        "## ACL Soccer SAM3D Pilot",
        (
            f"- Analyzed {len(results)} curated windows. "
            f"Usable: {len(usable)}, limited: {len(limited)}, poor: {len(poor)}."
        ),
    ]
    if best_case["fit_quality"] == "usable" and best_case["view_type"] == "live" and best_case["candidate_frame"] is not None:
        lines.append(
            (
                f"- Best case: `{best_case['clip']}` was `{best_case['fit_quality']}`. "
                f"Candidate frame `{best_case['candidate_frame']}` remained a coarse, literature-consistent pattern check "
                f"(valgus {format_angle(best_case['peak_knee_valgus'])} deg, "
                f"flexion {format_angle(best_case['min_knee_flexion'])} deg)."
            )
        )
    else:
        lines.append(
            (
                f"- Best available window: `{best_case['clip']}` was `{best_case['fit_quality']}`. "
                f"{best_case['takeaway']}"
            )
        )
    lines.append(
        (
            f"- Failure case: `{failure_case['clip']}` was `{failure_case['fit_quality']}` due to "
            f"`{failure_case['failure_reason'] or 'review downgrade'}`."
        )
    )
    lines.append(
        (
            "- Current takeaway: SAM3D looks promising on short, manually curated windows with a stable target athlete, "
            "but not for broad automatic screening of broadcast footage."
        )
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def preflight_or_raise(args):
    import torch

    if not args.checkpoint_path or not args.mhr_path:
        raise RuntimeError("checkpoint_path and mhr_path are required for a real run")
    if str(args.device) != "cuda":
        raise RuntimeError("device must be cuda for this pilot")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this pilot")
    device_name = torch.cuda.get_device_name(0)
    print(f"[pilot] host={socket.gethostname()} device={args.device} gpu={device_name}")


def parse_args():
    parser = argparse.ArgumentParser(description="Minimal ACL soccer pilot runner")
    parser.add_argument("--manifest_path", default="acl_soccer_manifest.local.json")
    parser.add_argument("--review_path", default="acl_soccer_review.local.json")
    parser.add_argument("--output_dir", default="tmp/acl_soccer_minimal")
    parser.add_argument("--checkpoint_path", default=os.environ.get("SAM3D_CHECKPOINT_PATH", ""))
    parser.add_argument("--mhr_path", default=os.environ.get("SAM3D_MHR_PATH", ""))
    parser.add_argument("--detector_name", default="vitdet")
    parser.add_argument("--detector_path", default=os.environ.get("SAM3D_DETECTOR_PATH", ""))
    parser.add_argument("--fov_name", default="moge2")
    parser.add_argument("--fov_path", default=os.environ.get("SAM3D_FOV_PATH", ""))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--min_iou", type=float, default=0.5)
    parser.add_argument("--allow_repo_fallback", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    manifest = load_manifest(args.manifest_path)
    reviews = load_review_map(args.review_path)

    for clip in manifest:
        if clip["name"] not in reviews:
            raise RuntimeError(f"Missing review sidecar entry for clip {clip['name']}")

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        print(f"[pilot] validated {len(manifest)} manifest entries and {len(reviews)} review entries")
        return

    preflight_or_raise(args)
    estimator = build_estimator(args)

    results = []
    for clip in manifest:
        result = process_clip(
            window=clip,
            review=reviews[clip["name"]],
            estimator=estimator,
            output_root=args.output_dir,
            min_iou=args.min_iou,
            allow_repo_fallback=args.allow_repo_fallback,
        )
        results.append(result)

    summary_path = write_summary_csv(results, args.output_dir)
    memo_path = write_professor_update(results, args.output_dir)
    print(f"[pilot] summary={summary_path}")
    print(f"[pilot] memo={memo_path}")


if __name__ == "__main__":
    main()
