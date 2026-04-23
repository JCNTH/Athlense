#!/usr/bin/env python3
"""Per-frame sweep: extract every frame of a video, run YOLO+SAM2+SAM3D on each,
dump a browsable gallery of artifacts per frame.

For each frame N (zero-padded), writes:
    <out>/frames/<NNNN>/input.jpg
    <out>/frames/<NNNN>/yolo_bboxes.jpg
    <out>/frames/<NNNN>/mask_<i>.png          (one per person)
    <out>/frames/<NNNN>/mask_overlay.jpg      (all masks alpha-blended)
    <out>/frames/<NNNN>/no_mask_mesh.jpg      (SAM 3D, masks off)
    <out>/frames/<NNNN>/with_mask_mesh.jpg    (SAM 3D, masks on)
    <out>/frames/<NNNN>/side_by_side.jpg
    <out>/frames/<NNNN>/summary.json
<out>/index.html                               (browsable gallery)
<out>/summary.json                              (aggregate per-frame info)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

SAM3D_DIR = os.environ.get("SAM3D_CODE_DIR", "/home/cmumbl/Code/sam-3d-body")
SAM2_DIR = os.environ.get("SAM2_DIR", "/home/cmumbl/Code/samurai/sam2")
YOLO_PT = os.environ.get("YOLO_WEIGHTS", "/home/cmumbl/Code/samurai/yolo11x.pt")
CKPT = os.path.expanduser("~/Code/sam-3d-body/checkpoints/sam-3d-body-dinov3/model.ckpt")
MHR = os.path.expanduser("~/Code/sam-3d-body/checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt")

PERSON_MESH_COLORS = [
    (0.0, 0.467, 0.8),
    (0.8, 0.333, 0.0),
    (0.482, 0.176, 0.545),
    (0.176, 0.545, 0.306),
    (0.545, 0.420, 0.176),
    (0.176, 0.420, 0.545),
]
MASK_COLORS_BGR = [
    (255, 128, 0),
    (0, 128, 255),
    (255, 0, 200),
    (0, 200, 128),
    (0, 255, 255),
    (255, 255, 0),
]


def draw_bboxes(img, boxes):
    out = img.copy()
    for i, b in enumerate(boxes):
        x1, y1, x2, y2 = map(int, b)
        color = MASK_COLORS_BGR[i % len(MASK_COLORS_BGR)]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, f"P{i}", (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return out


def compose_mask_overlay(img, masks):
    if masks is None or len(masks) == 0:
        return img.copy()
    overlay = img.copy().astype(np.float32)
    for i, m in enumerate(masks):
        color = MASK_COLORS_BGR[i % len(MASK_COLORS_BGR)]
        colored = np.zeros_like(overlay)
        for c in range(3):
            colored[..., c] = m * color[c]
        overlay = np.where(m[..., None], overlay * 0.5 + colored * 0.5, overlay)
    return overlay.clip(0, 255).astype(np.uint8)


def render_meshes(img, outputs, estimator, Renderer):
    out = img.copy()
    for i, person in enumerate(outputs):
        try:
            verts = person.get("pred_vertices")
            cam_t = person.get("pred_cam_t")
            focal = float(person.get("focal_length", 1200.0))
            if verts is None or cam_t is None:
                continue
            verts_np = verts.cpu().numpy() if hasattr(verts, "cpu") else np.array(verts)
            cam_t_np = cam_t.cpu().numpy() if hasattr(cam_t, "cpu") else np.array(cam_t)
            renderer = Renderer(focal_length=focal, faces=estimator.faces)
            color = PERSON_MESH_COLORS[i % len(PERSON_MESH_COLORS)]
            rendered = renderer(verts_np, cam_t_np, out,
                                mesh_base_color=color, scene_bg_color=(1, 1, 1))
            out = (rendered * 255).astype(np.uint8)
        except Exception as e:
            print(f"  render p{i} failed: {e}", flush=True)
    return out


def label_strip(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(out, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--frame-stride", type=int, default=1,
                        help="Process every Nth frame (1 = all frames)")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Cap on number of frames processed (0 = no cap)")
    parser.add_argument("--yolo-iou", type=float, default=0.5)
    parser.add_argument("--yolo-conf", type=float, default=0.25)
    parser.add_argument("--min-bbox-height", type=int, default=80)
    parser.add_argument("--skip-no-mask", action="store_true",
                        help="Only run the with-mask path (half the SAM3D cost)")
    args = parser.parse_args()

    sys.path.insert(0, SAM3D_DIR)

    # -------- Load all models once ----------------------------------------
    print("[load] YOLO11x...", flush=True)
    from ultralytics import YOLO
    yolo = YOLO(YOLO_PT)

    print("[load] SAM2...", flush=True)
    from tools.build_sam import HumanSegmentor
    segmentor = HumanSegmentor(name="sam2", device="cuda", path=SAM2_DIR)

    print("[load] SAM 3D Body...", flush=True)
    config_link = Path(SAM3D_DIR) / "model_config.yaml"
    config_src = Path(CKPT).parent / "model_config.yaml"
    if not config_link.exists() and config_src.exists():
        config_link.symlink_to(config_src)

    import torch
    from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
    from tools.build_detector import HumanDetector
    from tools.build_fov_estimator import FOVEstimator
    from sam_3d_body.visualization.renderer import Renderer

    device = torch.device("cuda")
    model, model_cfg = load_sam_3d_body(CKPT, device=device, mhr_path=MHR)
    estimator = SAM3DBodyEstimator(
        sam_3d_body_model=model,
        model_cfg=model_cfg,
        human_detector=HumanDetector(name="vitdet", device=device),
        human_segmentor=segmentor,
        fov_estimator=FOVEstimator(name="moge2", device=device),
    )

    # -------- Open video --------------------------------------------------
    out_root = Path(args.out_dir)
    frames_dir = out_root / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {args.video}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[video] {args.video}: {total_frames} frames @ {fps:.2f}fps, {w}x{h}", flush=True)

    aggregate = {
        "video": args.video,
        "fps": fps,
        "total_frames": total_frames,
        "frame_stride": args.frame_stride,
        "image_wh": [w, h],
        "frames": [],
    }

    processed = 0
    frame_idx = -1
    while True:
        ok, img_bgr = cap.read()
        if not ok:
            break
        frame_idx += 1
        if frame_idx % args.frame_stride != 0:
            continue
        if args.max_frames and processed >= args.max_frames:
            break

        fstr = f"{frame_idx:04d}"
        fdir = frames_dir / fstr
        fdir.mkdir(exist_ok=True)
        t_frame_start = time.time()

        # 1) YOLO
        res = yolo.predict(img_bgr, classes=[0], conf=args.yolo_conf,
                           iou=args.yolo_iou, verbose=False)
        yolo_raw = []
        if res and res[0].boxes is not None:
            yolo_raw = res[0].boxes.xyxy.cpu().numpy().tolist()
        yolo_boxes = [b for b in yolo_raw if (b[3] - b[1]) >= args.min_bbox_height]
        boxes_np = (np.array(yolo_boxes, dtype=np.float32)
                    if yolo_boxes else np.zeros((0, 4), dtype=np.float32))

        # 2) SAM2 masks
        sam2_masks, sam2_scores = None, None
        if len(boxes_np) > 0:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            try:
                sam2_masks, sam2_scores = segmentor.run_sam(img_rgb, boxes_np)
            except Exception as e:
                print(f"  frame {frame_idx}: SAM2 failed: {e}", flush=True)

        # 3) SAM 3D without masks
        out_nomask = []
        nomask_latency = 0
        if not args.skip_no_mask and len(boxes_np) > 0:
            t0 = time.time()
            try:
                out_nomask = estimator.process_one_image(img_bgr, bboxes=boxes_np)
            except Exception as e:
                print(f"  frame {frame_idx}: SAM3D no-mask failed: {e}", flush=True)
            nomask_latency = int((time.time() - t0) * 1000)

        # 4) SAM 3D with masks
        out_withmask = []
        withmask_latency = 0
        if len(boxes_np) > 0 and sam2_masks is not None:
            t0 = time.time()
            try:
                out_withmask = estimator.process_one_image(
                    img_bgr, bboxes=boxes_np, masks=sam2_masks, use_mask=True,
                )
            except Exception as e:
                print(f"  frame {frame_idx}: SAM3D with-mask failed: {e}", flush=True)
            withmask_latency = int((time.time() - t0) * 1000)

        # 5) Write artifacts
        cv2.imwrite(str(fdir / "input.jpg"), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        cv2.imwrite(str(fdir / "yolo_bboxes.jpg"), draw_bboxes(img_bgr, yolo_boxes),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        if sam2_masks is not None:
            for i, m in enumerate(sam2_masks):
                cv2.imwrite(str(fdir / f"mask_{i}.png"),
                            (m.astype(np.uint8) * 255))
            cv2.imwrite(str(fdir / "mask_overlay.jpg"),
                        compose_mask_overlay(img_bgr, sam2_masks),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])

        if out_nomask:
            nomask_img = render_meshes(img_bgr, out_nomask, estimator, Renderer)
            cv2.imwrite(str(fdir / "no_mask_mesh.jpg"), nomask_img,
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
        else:
            nomask_img = img_bgr.copy()

        if out_withmask:
            withmask_img = render_meshes(img_bgr, out_withmask, estimator, Renderer)
            cv2.imwrite(str(fdir / "with_mask_mesh.jpg"), withmask_img,
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
        else:
            withmask_img = img_bgr.copy()

        # Side-by-side
        sbs = np.hstack([
            label_strip(img_bgr, f"INPUT f={frame_idx}"),
            label_strip(nomask_img, f"NO MASK ({len(out_nomask)} persons)"),
            label_strip(withmask_img, f"SAM2 MASK ({len(out_withmask)} persons)"),
        ])
        cv2.imwrite(str(fdir / "side_by_side.jpg"), sbs, [cv2.IMWRITE_JPEG_QUALITY, 85])

        summary = {
            "frame_index": frame_idx,
            "yolo_boxes_raw": yolo_raw,
            "yolo_boxes_kept": yolo_boxes,
            "sam2_mask_count": 0 if sam2_masks is None else int(len(sam2_masks)),
            "sam2_scores": [] if sam2_scores is None else sam2_scores.tolist(),
            "no_mask_persons": len(out_nomask),
            "no_mask_latency_ms": nomask_latency,
            "with_mask_persons": len(out_withmask),
            "with_mask_latency_ms": withmask_latency,
            "frame_total_ms": int((time.time() - t_frame_start) * 1000),
        }
        with open(fdir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        aggregate["frames"].append(summary)

        processed += 1
        if processed % 10 == 0 or processed == 1:
            print(f"[frame {frame_idx}] yolo={len(yolo_raw)}→{len(yolo_boxes)} "
                  f"masks={0 if sam2_masks is None else len(sam2_masks)} "
                  f"nomask={len(out_nomask)} withmask={len(out_withmask)} "
                  f"({summary['frame_total_ms']}ms)", flush=True)

    cap.release()

    with open(out_root / "summary.json", "w") as f:
        json.dump(aggregate, f, indent=2)

    # -------- Generate HTML gallery ---------------------------------------
    print("[gallery] writing index.html...", flush=True)
    write_gallery(out_root, aggregate)
    print(f"[done] {processed} frames processed. Open {out_root}/index.html", flush=True)


def write_gallery(out_root: Path, aggregate: dict):
    frames = aggregate["frames"]
    rows = []
    for s in frames:
        idx = s["frame_index"]
        fstr = f"{idx:04d}"
        rows.append(f'''
          <tr id="f{fstr}">
            <td class="idx">{idx}</td>
            <td>{len(s.get("yolo_boxes_kept", []))}/{len(s.get("yolo_boxes_raw", []))}</td>
            <td>{s["sam2_mask_count"]}</td>
            <td>{s["no_mask_persons"]} ({s["no_mask_latency_ms"]}ms)</td>
            <td>{s["with_mask_persons"]} ({s["with_mask_latency_ms"]}ms)</td>
            <td><a href="#f{fstr}" onclick="show(\'{fstr}\')">view</a></td>
          </tr>
        ''')
    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Athlense per-frame sweep — {aggregate['video']}</title>
  <style>
    body {{ font: 13px/1.4 -apple-system, Inter, sans-serif; margin: 0; background: #f4f3ee; color: #222; }}
    .topbar {{ padding: 14px 20px; background: #fafaf7; border-bottom: 1px solid rgba(0,0,0,0.06); }}
    .flex {{ display: flex; height: calc(100vh - 56px); }}
    .list {{ flex: 0 0 420px; overflow: auto; border-right: 1px solid rgba(0,0,0,0.06); background: #fafaf7; }}
    .view {{ flex: 1; overflow: auto; padding: 18px; }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ padding: 6px 8px; border-bottom: 1px solid rgba(0,0,0,0.04); text-align: left; font-variant-numeric: tabular-nums; }}
    th {{ position: sticky; top: 0; background: #eee9dc; }}
    tr:hover {{ background: #f0ecde; }}
    .idx {{ font-family: 'JetBrains Mono', monospace; color: #4f5d75; }}
    img {{ max-width: 100%; display: block; margin: 6px 0 14px; border: 1px solid rgba(0,0,0,0.08); }}
    h2 {{ font-size: 14px; margin: 18px 0 4px; color: #4f5d75; text-transform: uppercase; letter-spacing: 0.08em; }}
    .row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
    .empty {{ color: #999; padding: 40px; text-align: center; }}
  </style>
</head>
<body>
  <div class="topbar">
    <b>Athlense per-frame sweep</b> — {aggregate['video']} —
    {len(frames)} frames processed (stride {aggregate['frame_stride']}) — {aggregate['image_wh'][0]}×{aggregate['image_wh'][1]}
  </div>
  <div class="flex">
    <div class="list">
      <table>
        <thead>
          <tr>
            <th>frame</th><th>yolo kept/raw</th><th>sam2 masks</th>
            <th>no-mask (ms)</th><th>with-mask (ms)</th><th></th>
          </tr>
        </thead>
        <tbody>{''.join(rows)}</tbody>
      </table>
    </div>
    <div class="view" id="view">
      <div class="empty">← pick a frame</div>
    </div>
  </div>
  <script>
    function show(fstr) {{
      const base = 'frames/' + fstr + '/';
      document.getElementById('view').innerHTML = `
        <h2>Frame ${{parseInt(fstr,10)}} — pipeline stages</h2>
        <h2>1. Input</h2>
        <img src="${{base}}input.jpg">
        <h2>2. YOLO11x bboxes (kept after min-height filter)</h2>
        <img src="${{base}}yolo_bboxes.jpg">
        <h2>3. SAM2 masks overlaid</h2>
        <img src="${{base}}mask_overlay.jpg" onerror="this.style.display='none'">
        <h2>4. SAM 3D Body — NO MASK vs WITH MASK</h2>
        <div class="row">
          <img src="${{base}}no_mask_mesh.jpg">
          <img src="${{base}}with_mask_mesh.jpg">
        </div>
        <h2>5. Side-by-side</h2>
        <img src="${{base}}side_by_side.jpg">
        <h2>summary.json</h2>
        <pre><code id="js"></code></pre>
      `;
      fetch(base + 'summary.json').then(r => r.text()).then(t => {{
        document.getElementById('js').textContent = t;
      }});
    }}
  </script>
</body>
</html>
"""
    (out_root / "index.html").write_text(html)


if __name__ == "__main__":
    main()
