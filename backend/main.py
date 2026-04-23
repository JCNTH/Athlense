"""Athlense FastAPI backend — sports biomechanics research platform."""
import asyncio
import os
import json
import time
import uuid
import base64
import shutil
import tempfile
import logging
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse

from models.schemas import (
    SSEEvent, ClipResponse, ExtractRequest, YouTubeIngestRequest, InferRequest,
)
from services.storage import get_supabase, upload_to_storage, download_from_storage, get_signed_url, get_signed_urls_batch

logger = logging.getLogger(__name__)

app = FastAPI(title="Athlense", version="0.2.0")

# CORS
origins = os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── SSE helper ──────────────────────────────────────────────

def sse_event(step: str, status: str, detail: str, pct: Optional[int] = None, data: Optional[dict] = None, elapsed_s: Optional[float] = None) -> str:
    payload = {"step": step, "status": status, "detail": detail, "elapsed_s": elapsed_s or 0}
    if pct is not None:
        payload["pct"] = pct
    if data is not None:
        payload["data"] = data
    return f"data: {json.dumps(payload)}\n\n"


# ── Health ──────────────────────────────────────────────────

@app.get("/health")
async def health():
    sb_ok = False
    try:
        sb = get_supabase()
        sb.table("clips").select("clip_id").limit(1).execute()
        sb_ok = True
    except Exception:
        pass

    inference_mode = os.getenv("INFERENCE_MODE", "local")

    # Check GPU server health if remote
    gpu_available = False
    if inference_mode == "remote":
        try:
            import httpx
            inference_url = os.getenv("INFERENCE_URL", "http://172.24.56.10:8001")
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{inference_url}/health")
                if resp.status_code == 200:
                    gpu_available = resp.json().get("model_loaded", False)
        except Exception:
            pass

    return {
        "status": "ok",
        "inference_mode": inference_mode,
        "gpu_available": gpu_available,
        "models": ["sam3d-body-dinov3", "sam3d-body-vith"],
        "supabase": sb_ok,
    }


# ── Upload (file) ──────────────────────────────────────────

@app.post("/upload")
async def upload_video(
    file: UploadFile = File(...),
    sport: str = Form("unknown"),
    description: str = Form(""),
    tags: str = Form(""),
):
    # Read the file content eagerly BEFORE the async generator starts.
    # file.file is a SpooledTemporaryFile that gets closed when the request
    # context ends — reading it inside a lazy generator causes "I/O operation
    # on closed file" errors.
    file_content = await file.read()
    original_filename = file.filename
    original_content_type = file.content_type

    async def generate():
        t0 = time.time()
        tmp_path = None
        try:
            clip_id = uuid.uuid4().hex[:12]

            yield sse_event("uploading", "active", f"Uploading {original_filename}...")

            # Write pre-read bytes to a temp file for OpenCV probing
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
                tmp.write(file_content)
                tmp_path = tmp.name

            # Probe video metadata with OpenCV
            yield sse_event("probing", "active", "Extracting video metadata...")
            import cv2
            cap = cv2.VideoCapture(tmp_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration_s = frame_count / fps if fps > 0 else 0
            cap.release()

            # Upload to Supabase storage
            yield sse_event("storing", "active", "Uploading to storage...", pct=60)
            storage_path = f"{clip_id}/{original_filename}"
            file_size = len(file_content)
            upload_to_storage("videos", storage_path, file_content, original_content_type or "video/mp4")

            # Insert DB record
            yield sse_event("saving", "active", "Saving metadata...", pct=85)
            sb = get_supabase()
            sb.table("clips").insert({
                "clip_id": clip_id,
                "filename": original_filename,
                "sport": sport,
                "recording_fps": fps,
                "clip_duration_s": round(duration_s, 2),
                "resolution_w": w,
                "resolution_h": h,
                "frame_count": frame_count,
                "file_size_bytes": file_size,
                "storage_path": storage_path,
                "description": description,
                "tags": [t.strip() for t in tags.split(",") if t.strip()] if tags else [],
                "source": "upload",
            }).execute()

            yield sse_event("complete", "done", "Upload complete", pct=100, data={
                "clip_id": clip_id,
                "filename": original_filename,
                "fps": fps,
                "duration_s": round(duration_s, 2),
                "resolution": f"{w}x{h}",
                "elapsed_s": round(time.time() - t0, 1),
            })
        except Exception as e:
            logger.exception("Upload failed")
            yield sse_event("error", "error", f"Upload failed: {str(e)[:300]}")
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    return StreamingResponse(generate(), media_type="text/event-stream")


# ── Upload (YouTube) ────────────────────────────────────────

@app.post("/upload/youtube")
async def upload_youtube(req: YouTubeIngestRequest):
    async def generate():
        t0 = time.time()
        try:
            clip_id = uuid.uuid4().hex[:12]

            yield sse_event("fetching", "active", "Fetching video info...")

            import subprocess
            # Get video info
            info_cmd = ["yt-dlp", "--js-runtimes", "node", "--dump-json", "--no-download", req.url]
            result = subprocess.run(info_cmd, capture_output=True, text=True, timeout=30)
            if result.returncode != 0:
                yield sse_event("error", "error", f"yt-dlp error: {result.stderr[:200]}")
                return
            info = json.loads(result.stdout)
            title = info.get("title", "video")

            # Download + trim
            yield sse_event("downloading", "active", f"Downloading: {title[:50]}...", pct=20)
            tmp_dir = tempfile.mkdtemp()
            tmp_path = os.path.join(tmp_dir, "video.mp4")

            dl_cmd = ["yt-dlp", "--js-runtimes", "node", "-f", "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
                       "--merge-output-format", "mp4", "-o", tmp_path, req.url]

            # Add time range if specified
            if req.start_s is not None or req.end_s is not None:
                section = f"*{req.start_s or 0}-{req.end_s or ''}"
                dl_cmd.extend(["--download-sections", section])

            dl_result = subprocess.run(dl_cmd, capture_output=True, timeout=120)
            if dl_result.returncode != 0:
                yield sse_event("error", "error", f"yt-dlp download failed: {dl_result.stderr[:200] if dl_result.stderr else 'unknown error'}")
                shutil.rmtree(tmp_dir, ignore_errors=True)
                return

            # Find the output file (yt-dlp may produce .mp4 in the temp dir)
            if not os.path.exists(tmp_path):
                mp4_files = [f for f in os.listdir(tmp_dir) if f.endswith(".mp4")]
                if mp4_files:
                    tmp_path = os.path.join(tmp_dir, mp4_files[0])
                else:
                    yield sse_event("error", "error", "Download produced no MP4 file")
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                    return

            yield sse_event("probing", "active", "Extracting metadata...", pct=60)
            import cv2
            cap = cv2.VideoCapture(tmp_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration_s = frame_count / fps if fps > 0 else 0
            cap.release()

            # Upload to storage
            yield sse_event("storing", "active", "Uploading to storage...", pct=75)
            import re as _re
            safe_title = _re.sub(r'[^a-zA-Z0-9_\-]', '_', title[:40])
            filename = f"{safe_title}.mp4"
            storage_path = f"{clip_id}/{filename}"
            with open(tmp_path, "rb") as f:
                content = f.read()
            upload_to_storage("videos", storage_path, content, "video/mp4")

            # Insert DB record
            yield sse_event("saving", "active", "Saving metadata...", pct=90)
            sb = get_supabase()
            sb.table("clips").insert({
                "clip_id": clip_id,
                "filename": filename,
                "original_url": req.url,
                "sport": req.sport,
                "recording_fps": fps,
                "clip_duration_s": round(duration_s, 2),
                "resolution_w": w,
                "resolution_h": h,
                "frame_count": frame_count,
                "file_size_bytes": len(content),
                "storage_path": storage_path,
                "source": "youtube",
            }).execute()

            shutil.rmtree(tmp_dir, ignore_errors=True)

            yield sse_event("complete", "done", "YouTube ingest complete", pct=100, data={
                "clip_id": clip_id,
                "filename": filename,
                "title": title,
                "fps": fps,
                "duration_s": round(duration_s, 2),
                "resolution": f"{w}x{h}",
                "elapsed_s": round(time.time() - t0, 1),
            })
        except Exception as e:
            logger.exception("YouTube ingest failed")
            yield sse_event("error", "error", f"YouTube ingest failed: {str(e)[:300]}")

    return StreamingResponse(generate(), media_type="text/event-stream")


# ── Clips CRUD ──────────────────────────────────────────────

@app.get("/clips")
async def list_clips(
    sport: Optional[str] = Query(None),
    limit: int = Query(50, le=200),
    offset: int = Query(0),
):
    sb = get_supabase()
    query = sb.table("clips").select("*, inference_runs(id)", count="exact").order("created_at", desc=True)
    if sport:
        query = query.eq("sport", sport)
    result = query.range(offset, offset + limit - 1).execute()

    clips = []
    for row in result.data:
        run_count = len(row.pop("inference_runs", []))
        clips.append({**row, "run_count": run_count})

    return {"clips": clips, "total": result.count}


@app.delete("/clips/{clip_id}")
async def delete_clip(clip_id: str):
    sb = get_supabase()

    # Get clip for storage path
    clip = sb.table("clips").select("*").eq("clip_id", clip_id).single().execute()
    if not clip.data:
        raise HTTPException(404, "Clip not found")

    # Delete from storage (best effort)
    try:
        sb.storage.from_("videos").remove([clip.data["storage_path"]])
    except Exception:
        pass

    # Delete extractions' frames from storage
    extractions = sb.table("frame_extractions").select("storage_prefix").eq("clip_id", clip_id).execute()
    for ext in extractions.data:
        prefix = ext.get("storage_prefix", "")
        if prefix:
            try:
                files = sb.storage.from_("frames").list(prefix)
                if files:
                    sb.storage.from_("frames").remove([f"{prefix}/{f['name']}" for f in files])
            except Exception:
                pass

    # DB cascade handles the rest
    sb.table("clips").delete().eq("clip_id", clip_id).execute()

    return {"status": "deleted", "clip_id": clip_id}


# ── Frame Extraction ────────────────────────────────────────

@app.post("/clips/{clip_id}/extract")
async def extract_frames(clip_id: str, req: ExtractRequest):
    async def generate():
        t0 = time.time()
        try:
            sb = get_supabase()

            # Get clip
            clip = sb.table("clips").select("*").eq("clip_id", clip_id).single().execute()
            if not clip.data:
                yield sse_event("error", "error", "Clip not found")
                return

            yield sse_event("downloading", "active", "Downloading video from storage...")

            # Download video
            video_bytes = download_from_storage("videos", clip.data["storage_path"])
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
                tmp.write(video_bytes)
                tmp_path = tmp.name

            # Extract frames
            yield sse_event("extracting", "active", "Extracting frames...", pct=20)

            from services.frame_extractor import extract_frames as do_extract
            frames = do_extract(
                tmp_path,
                strategy=req.strategy,
                num_frames=req.num_frames,
                fps_target=req.fps_target,
                start_s=req.start_s,
                end_s=req.end_s,
            )

            # Create extraction record
            extraction_id = str(uuid.uuid4())
            storage_prefix = f"{clip_id}/{extraction_id}"

            sb.table("frame_extractions").insert({
                "id": extraction_id,
                "clip_id": clip_id,
                "strategy": req.strategy,
                "frames_requested": req.num_frames,
                "frames_extracted": len(frames),
                "fps_target": req.fps_target,
                "start_s": req.start_s,
                "end_s": req.end_s,
                "storage_prefix": storage_prefix,
            }).execute()

            # Upload frames + insert metadata
            yield sse_event("uploading", "active", f"Uploading {len(frames)} frames...", pct=50)

            frame_rows = []
            for i, frame in enumerate(frames):
                frame_path = f"{storage_prefix}/{i:04d}.jpg"
                upload_to_storage("frames", frame_path, frame["jpeg_bytes"], "image/jpeg")

                frame_rows.append({
                    "extraction_id": extraction_id,
                    "clip_id": clip_id,
                    "seq": i,
                    "global_index": frame["global_index"],
                    "timestamp_s": round(frame["timestamp_s"], 4),
                    "storage_path": frame_path,
                    "width": frame["width"],
                    "height": frame["height"],
                })

                if (i + 1) % 5 == 0 or i == len(frames) - 1:
                    pct = 50 + int((i + 1) / len(frames) * 45)
                    yield sse_event("uploading", "active", f"Frame {i+1}/{len(frames)}", pct=pct)

            # Batch insert frame metadata
            sb.table("extracted_frames").insert(frame_rows).execute()

            os.unlink(tmp_path)

            yield sse_event("complete", "done", "Extraction complete", pct=100, data={
                "extraction_id": extraction_id,
                "frames_extracted": len(frames),
                "elapsed_s": round(time.time() - t0, 1),
            })
        except Exception as e:
            logger.exception("Frame extraction failed")
            yield sse_event("error", "error", f"Frame extraction failed: {str(e)[:300]}")

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.get("/inference/{run_id}/mesh-overlay")
async def get_mesh_overlay(
    run_id: str,
    frame_seq: int = Query(..., description="Frame sequence number"),
):
    """Return projected 2D mesh data for all persons at a given frame — optimized for video overlay."""
    sb = get_supabase()

    # Get run metadata for clip_id
    run_result = sb.table("inference_runs").select("clip_id").eq("id", run_id).single().execute()
    if not run_result.data:
        raise HTTPException(404, "Run not found")
    clip_id = run_result.data["clip_id"]

    # Get clip resolution
    clip_data = sb.table("clips").select("resolution_w, resolution_h").eq("clip_id", clip_id).single().execute()
    img_w = clip_data.data.get("resolution_w", 640) if clip_data.data else 640
    img_h = clip_data.data.get("resolution_h", 480) if clip_data.data else 480

    # Get mesh frames for this frame_seq (all persons)
    mf_result = (
        sb.table("mesh_frames")
        .select("person_id, cam_t, focal_length, vertices_path")
        .eq("inference_run_id", run_id)
        .eq("frame_seq", frame_seq)
        .execute()
    )

    # Get shared faces
    faces = []
    try:
        faces_bytes = download_from_storage("meshes", f"{clip_id}/{run_id}/faces.json")
        faces = json.loads(faces_bytes)
    except Exception:
        pass

    # Get tracked persons for colors
    tp_result = sb.table("tracked_persons").select("person_id, color, label").eq("inference_run_id", run_id).execute()
    person_info = {p["person_id"]: p for p in tp_result.data}

    # Build per-person projected meshes
    persons_meshes = []
    for mf in mf_result.data:
        pid = mf["person_id"]
        cam_t = mf.get("cam_t", [0, 0, 3])
        focal = mf.get("focal_length", 1200.0)
        verts_path = mf.get("vertices_path")

        if not verts_path:
            continue

        # Load vertices from storage
        try:
            verts_bytes = download_from_storage("meshes", verts_path)
            vertices_3d = json.loads(verts_bytes)
        except Exception:
            continue

        # Project 3D → 2D matching Renderer conventions (180° X-rot + cam_t[0] negate)
        projected = []
        cx, cy = img_w / 2, img_h / 2
        for v in vertices_3d:
            z = v[2] + cam_t[2]
            if z < 0.01:
                z = 0.01
            px = focal * (v[0] + cam_t[0]) / z + cx
            py = focal * (-v[1] - cam_t[1]) / z + cy
            projected.append([round(px, 1), round(py, 1)])

        info = person_info.get(pid, {})
        persons_meshes.append({
            "person_id": pid,
            "color": info.get("color", "#5b7fa6"),
            "label": info.get("label", f"Person {pid}"),
            "vertices_2d": projected,
        })

    return {
        "frame_seq": frame_seq,
        "img_w": img_w,
        "img_h": img_h,
        "faces": faces,
        "persons": persons_meshes,
    }


@app.get("/clips/{clip_id}/runs")
async def list_runs_for_clip(clip_id: str):
    """List all completed inference runs for a clip."""
    sb = get_supabase()
    result = (
        sb.table("inference_runs")
        .select("id, clip_id, model_name, tracker_name, persons_detected, frames_processed, status, total_latency_ms, created_at")
        .eq("clip_id", clip_id)
        .eq("status", "done")
        .order("created_at", desc=True)
        .execute()
    )
    return {"runs": result.data}


@app.get("/clips/{clip_id}/extractions")
async def list_extractions(clip_id: str):
    sb = get_supabase()
    result = sb.table("frame_extractions").select("*").eq("clip_id", clip_id).order("created_at", desc=True).execute()
    return {"extractions": result.data}


@app.get("/extractions/{extraction_id}/frames")
async def list_frames(
    extraction_id: str,
    limit: int = Query(50, le=500),
    offset: int = Query(0),
):
    sb = get_supabase()
    result = (
        sb.table("extracted_frames")
        .select("*")
        .eq("extraction_id", extraction_id)
        .order("seq")
        .range(offset, offset + limit - 1)
        .execute()
    )

    # Add signed URLs in a single batch call
    paths = [f["storage_path"] for f in result.data]
    signed_urls = get_signed_urls_batch("frames", paths) if paths else []

    frames = []
    for f, url in zip(result.data, signed_urls):
        frames.append({**f, "url": url})

    return {"frames": frames}


@app.get("/clips/{clip_id}/video-url")
async def get_video_url(clip_id: str):
    """Return a signed URL for the video file."""
    sb = get_supabase()
    result = sb.table("clips").select("storage_path").eq("clip_id", clip_id).single().execute()
    if not result.data:
        raise HTTPException(404, "Clip not found")
    url = get_signed_url("videos", result.data["storage_path"], expires_in=3600)
    return {"url": url}


@app.get("/inference/recent")
async def get_recent_runs(limit: int = Query(5, le=20)):
    """Return the most recent completed inference runs."""
    sb = get_supabase()
    result = (
        sb.table("inference_runs")
        .select("id, clip_id, model_name, persons_detected, frames_processed, status, total_latency_ms, created_at")
        .eq("status", "done")
        .order("created_at", desc=True)
        .limit(limit)
        .execute()
    )
    return {"runs": result.data}


# ══════════════════════════════════════════════════════════════
# Phase 2 — Inference Pipeline
# ══════════════════════════════════════════════════════════════


@app.post("/clips/{clip_id}/infer")
async def run_inference(clip_id: str, req: InferRequest):
    """
    Full inference pipeline with SSE progress streaming.

    Steps:
    1. Retrieve/extract frames
    2. Run person detection (via SAM 3D Body's built-in detector)
    3. Track persons across frames
    4. Run SAM 3D Body mesh recovery per person per frame
    5. Compute biomechanics (joint angles)
    6. Flag ACL risk events
    7. Store everything in Supabase
    """
    async def generate():
        t0 = time.time()
        sb = get_supabase()

        # ── 0. Validate clip ──────────────────────────────
        try:
            clip = sb.table("clips").select("*").eq("clip_id", clip_id).single().execute()
        except Exception:
            yield sse_event("error", "error", f"Clip {clip_id} not found")
            return

        if not clip.data:
            yield sse_event("error", "error", f"Clip {clip_id} not found")
            return

        # Create inference run record
        run_id = str(uuid.uuid4())
        sb.table("inference_runs").insert({
            "id": run_id,
            "clip_id": clip_id,
            "model_name": req.model,
            "detector_name": req.detector,
            "tracker_name": req.tracker,
            "confidence_threshold": req.confidence_threshold,
            "max_persons": req.max_persons,
            "status": "running",
        }).execute()

        try:
            # ── 1. Get frames ─────────────────────────────
            yield sse_event("extracting", "active", "Preparing frames...", pct=5,
                            elapsed_s=round(time.time() - t0, 1))

            frame_records = []
            extraction_id = req.extraction_id

            if extraction_id:
                # Reuse existing extraction
                result = (
                    sb.table("extracted_frames")
                    .select("*")
                    .eq("extraction_id", extraction_id)
                    .order("seq")
                    .execute()
                )
                frame_records = result.data
                if not frame_records:
                    yield sse_event("error", "error", f"No frames found for extraction {extraction_id}")
                    sb.table("inference_runs").update({"status": "error"}).eq("id", run_id).execute()
                    return
            else:
                # Extract new frames from the video
                yield sse_event("extracting", "active", "Downloading video for frame extraction...", pct=5)

                video_bytes = download_from_storage("videos", clip.data["storage_path"])
                with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
                    tmp.write(video_bytes)
                    tmp_path = tmp.name

                from services.frame_extractor import extract_frames as do_extract
                raw_frames = do_extract(
                    tmp_path,
                    strategy=req.frame_strategy,
                    num_frames=req.num_frames,
                )

                # Create extraction record
                extraction_id = str(uuid.uuid4())
                storage_prefix = f"{clip_id}/{extraction_id}"

                sb.table("frame_extractions").insert({
                    "id": extraction_id,
                    "clip_id": clip_id,
                    "strategy": req.frame_strategy,
                    "frames_requested": req.num_frames,
                    "frames_extracted": len(raw_frames),
                    "storage_prefix": storage_prefix,
                }).execute()

                yield sse_event("extracting", "active",
                                f"Uploading {len(raw_frames)} extracted frames...", pct=10)

                rows_to_insert = []
                for i, frame in enumerate(raw_frames):
                    frame_path = f"{storage_prefix}/{i:04d}.jpg"
                    upload_to_storage("frames", frame_path, frame["jpeg_bytes"], "image/jpeg")
                    row = {
                        "extraction_id": extraction_id,
                        "clip_id": clip_id,
                        "seq": i,
                        "global_index": frame["global_index"],
                        "timestamp_s": round(frame["timestamp_s"], 4),
                        "storage_path": frame_path,
                        "width": frame["width"],
                        "height": frame["height"],
                    }
                    rows_to_insert.append(row)

                sb.table("extracted_frames").insert(rows_to_insert).execute()
                frame_records = rows_to_insert

                os.unlink(tmp_path)

            total_frames = len(frame_records)
            yield sse_event("extracting", "done", f"{total_frames} frames ready", pct=15,
                            elapsed_s=round(time.time() - t0, 1))

            # ── 2–3. Download frame images in batches + run inference ──
            yield sse_event("detecting", "active", "Loading frame images for detection...", pct=18)

            timestamps = [frec.get("timestamp_s", 0.0) for frec in frame_records]
            inference_mode = os.getenv("INFERENCE_MODE", "local")

            from services.sam3d_service import infer_frame as sam3d_infer_frame, infer_batch as sam3d_infer_batch

            all_frame_results = []
            shared_faces = None
            DOWNLOAD_BATCH_SIZE = 10

            # Tracks the joint-index layout returned by whichever backend ran.
            # Real SAM 3D Body (remote or local CPU) returns MHR70; the mock
            # generator emits SMPL-X. Defaults to "smplx" to preserve the
            # historical behavior of compute_joint_angles when no result is
            # tagged.
            inference_joint_format = "smplx"

            if inference_mode == "remote":
                # Remote mode: download in batches of 10, use batch inference
                for batch_start in range(0, total_frames, DOWNLOAD_BATCH_SIZE):
                    batch_end = min(batch_start + DOWNLOAD_BATCH_SIZE, total_frames)
                    batch_records = frame_records[batch_start:batch_end]

                    yield sse_event("downloading_frames", "active",
                                    f"Downloading frames {batch_start+1}-{batch_end}/{total_frames}...",
                                    pct=18 + int(batch_start / total_frames * 10),
                                    elapsed_s=round(time.time() - t0, 1))

                    batch_frames = []
                    for i, frec in enumerate(batch_records):
                        img_bytes = download_from_storage("frames", frec["storage_path"])
                        img_b64 = base64.b64encode(img_bytes).decode("utf-8")
                        batch_frames.append({"seq": batch_start + i, "image_b64": img_b64})

                    yield sse_event("inferring", "active",
                                    f"SAM 3D Body: inferring batch {batch_start+1}-{batch_end}/{total_frames} (remote GPU)...",
                                    pct=28 + int(batch_end / total_frames * 27),
                                    elapsed_s=round(time.time() - t0, 1))

                    batch_result = await sam3d_infer_batch(batch_frames, return_vertices=True)
                    n_persons_batch = 0

                    for fr in batch_result.get("results", []):
                        all_frame_results.append({
                            "seq": fr["seq"],
                            "persons": fr.get("persons", []),
                        })
                        n_persons_batch += len(fr.get("persons", []))
                    if shared_faces is None:
                        shared_faces = batch_result.get("faces", [])
                    batch_format = batch_result.get("joint_format")
                    if batch_format:
                        inference_joint_format = batch_format

                    pct = 28 + int(batch_end / total_frames * 27)
                    yield sse_event("inferring", "active",
                                    f"SAM 3D Body: {batch_end}/{total_frames} frames done ({n_persons_batch} persons in batch)",
                                    pct=pct, elapsed_s=round(time.time() - t0, 1))
            else:
                # Local mode: download in batches of 10, infer per-frame
                for batch_start in range(0, total_frames, DOWNLOAD_BATCH_SIZE):
                    batch_end = min(batch_start + DOWNLOAD_BATCH_SIZE, total_frames)
                    batch_records = frame_records[batch_start:batch_end]

                    yield sse_event("downloading_frames", "active",
                                    f"Downloading frames {batch_start+1}-{batch_end}/{total_frames}...",
                                    pct=18 + int(batch_start / total_frames * 10),
                                    elapsed_s=round(time.time() - t0, 1))

                    batch_images_b64 = []
                    for frec in batch_records:
                        img_bytes = download_from_storage("frames", frec["storage_path"])
                        batch_images_b64.append(base64.b64encode(img_bytes).decode("utf-8"))

                    for j, img_b64 in enumerate(batch_images_b64):
                        frame_idx = batch_start + j
                        yield sse_event("inferring", "active",
                                        f"SAM 3D Body: frame {frame_idx+1}/{total_frames} (local)...",
                                        pct=28 + int((frame_idx + 1) / total_frames * 27),
                                        elapsed_s=round(time.time() - t0, 1))
                        result = await sam3d_infer_frame(img_b64, bboxes=None, return_vertices=True)
                        all_frame_results.append({
                            "seq": frame_idx,
                            "persons": result.get("persons", []),
                        })
                        if shared_faces is None:
                            shared_faces = result.get("faces", [])
                        frame_format = result.get("joint_format")
                        if frame_format:
                            inference_joint_format = frame_format

                    pct = 28 + int(batch_end / total_frames * 27)
                    yield sse_event("inferring", "active",
                                    f"SAM 3D Body: {batch_end}/{total_frames} frames complete",
                                    pct=pct, elapsed_s=round(time.time() - t0, 1))

            total_detections = sum(len(fr.get("persons", [])) for fr in all_frame_results)
            yield sse_event("inferring", "done",
                            f"Inference complete — {total_detections} detections across {total_frames} frames",
                            pct=55, elapsed_s=round(time.time() - t0, 1))

            # ── 4. Track persons across frames ─────────────
            yield sse_event("tracking", "active",
                            f"Tracking {total_detections} detections across {total_frames} frames (IoU matching)...",
                            pct=58)

            from services.tracker_service import track_persons

            # Build detections_per_frame from inference results
            detections_per_frame = []
            for frame_result in all_frame_results:
                frame_dets = []
                for person in frame_result.get("persons", []):
                    frame_dets.append({
                        "bbox": person.get("bbox", [0, 0, 0, 0]),
                        "confidence": person.get("confidence", 0.9),
                    })
                detections_per_frame.append(frame_dets)

            tracking_result = track_persons(detections_per_frame)
            tracked_persons = tracking_result["tracked_persons"]
            assignments = tracking_result["assignments"]

            # Filter to max_persons (keep those with most frames)
            tracked_persons.sort(key=lambda p: p["total_frames"], reverse=True)
            tracked_persons = tracked_persons[:req.max_persons]
            active_person_ids = {p["person_id"] for p in tracked_persons}

            num_persons = len(tracked_persons)
            yield sse_event("tracking", "done",
                            f"Tracked {num_persons} persons across {total_frames} frames",
                            pct=62, elapsed_s=round(time.time() - t0, 1))

            # ── 5. Store tracked persons in Supabase ───────
            yield sse_event("storing", "active", "Storing tracking data...", pct=64)

            # Assign colors for persons
            PERSON_COLORS = [
                "#5b7fa6", "#a65b5b", "#5ba67f", "#a6a65b", "#7f5ba6",
                "#5ba6a6", "#a67f5b", "#5b5ba6", "#a65b7f", "#7fa65b",
                "#a65ba6", "#5ba65b",
            ]

            person_rows = []
            for idx, person in enumerate(tracked_persons):
                person_rows.append({
                    "inference_run_id": run_id,
                    "person_id": person["person_id"],
                    "label": f"Person {person['person_id']}",
                    "color": PERSON_COLORS[idx % len(PERSON_COLORS)],
                    "total_frames": person["total_frames"],
                    "first_frame": person.get("frame_start", 0),
                    "last_frame": person.get("frame_end", 0),
                    "avg_confidence": person["avg_confidence"],
                    "clip_id": clip_id,
                })

            if person_rows:
                sb.table("tracked_persons").insert(person_rows).execute()

            # ── 6. Build per-person-per-frame data + store meshes ──
            yield sse_event("storing", "active", "Storing mesh data...", pct=66)

            # Map: (frame_seq, detection_idx) -> inference person data
            # We need to associate tracked person IDs with the per-frame inference results

            # Build a lookup: for each frame, map tracked_person_id -> inference person data
            person_frame_joints = {}  # person_id -> list of (frame_seq, joint_positions)
            mesh_rows = []

            for frame_idx, frame_result in enumerate(all_frame_results):
                frame_assigns = assignments[frame_idx] if frame_idx < len(assignments) else []
                inference_persons = frame_result.get("persons", [])

                for assign in frame_assigns:
                    pid = assign["person_id"]
                    if pid not in active_person_ids:
                        continue

                    det_idx = assign["detection_idx"]
                    if det_idx >= len(inference_persons):
                        continue

                    inf_person = inference_persons[det_idx]

                    # Collect joint positions for biomechanics
                    joint_pos = inf_person.get("joint_positions", [])
                    if pid not in person_frame_joints:
                        person_frame_joints[pid] = []
                    person_frame_joints[pid].append({
                        "frame_seq": frame_idx,
                        "timestamp_s": timestamps[frame_idx] if frame_idx < len(timestamps) else 0.0,
                        "joint_positions": joint_pos,
                        "cam_t": inf_person.get("cam_t", [0, 0, 0]),
                    })

                    # Store mesh frame data
                    vertices = inf_person.get("vertices", [])
                    cam_t = inf_person.get("cam_t", [0, 0, 3])
                    focal_length = inf_person.get("focal_length", 1200.0)
                    bbox = inf_person.get("bbox", [0, 0, 0, 0])

                    # Store vertices in Supabase storage (too large for DB column)
                    if vertices:
                        verts_path = f"{clip_id}/{run_id}/vertices/{pid}_{frame_idx}.json"
                        try:
                            verts_json = json.dumps(vertices).encode()
                            upload_to_storage("meshes", verts_path, verts_json, "application/json")
                        except Exception as ve:
                            logger.warning(f"Failed to store vertices for person {pid} frame {frame_idx}: {ve}")

                    mesh_rows.append({
                        "inference_run_id": run_id,
                        "person_id": pid,
                        "frame_seq": frame_idx,
                        "cam_t": list(cam_t) if not isinstance(cam_t, list) else cam_t,
                        "focal_length": focal_length,
                        "bbox_x1": float(bbox[0]) if len(bbox) >= 4 else 0,
                        "bbox_y1": float(bbox[1]) if len(bbox) >= 4 else 0,
                        "bbox_x2": float(bbox[2]) if len(bbox) >= 4 else 0,
                        "bbox_y2": float(bbox[3]) if len(bbox) >= 4 else 0,
                        "detection_confidence": inf_person.get("confidence", 0.9),
                        "joint_positions": joint_pos if joint_pos else None,
                        "vertices_path": f"{clip_id}/{run_id}/vertices/{pid}_{frame_idx}.json" if vertices else None,
                    })

            # Batch insert mesh frames (chunk to avoid payload limits)
            CHUNK_SIZE = 50
            for chunk_start in range(0, len(mesh_rows), CHUNK_SIZE):
                chunk = mesh_rows[chunk_start:chunk_start + CHUNK_SIZE]
                sb.table("mesh_frames").insert(chunk).execute()

            yield sse_event("storing", "done", f"Stored {len(mesh_rows)} mesh frames", pct=72,
                            elapsed_s=round(time.time() - t0, 1))

            # ── 7. Compute biomechanics ────────────────────
            yield sse_event("computing_biomechanics", "active",
                            "Computing joint angles...", pct=75)

            from services.biomechanics import compute_biomechanics_timeline

            all_biomechanics = {}  # person_id -> timeline

            for pid in active_person_ids:
                frames_data = person_frame_joints.get(pid, [])
                if not frames_data:
                    continue

                joint_arrays = [fd["joint_positions"] for fd in frames_data]
                frame_timestamps = [fd["timestamp_s"] for fd in frames_data]

                timeline = compute_biomechanics_timeline(
                    joint_arrays, frame_timestamps, joint_format=inference_joint_format,
                )

                # Attach frame_seq from the original data
                for i, entry in enumerate(timeline):
                    entry["frame_seq"] = frames_data[i]["frame_seq"]

                all_biomechanics[pid] = timeline

                # Update existing mesh_frames rows with computed angles
                for entry in timeline:
                    frame_seq = entry["frame_seq"]
                    # Extract only the angle columns (exclude frame_seq, timestamp_s)
                    angle_update = {
                        k: v for k, v in entry.items()
                        if k not in ("frame_seq", "timestamp_s")
                    }
                    sb.table("mesh_frames").update(angle_update) \
                        .eq("inference_run_id", run_id) \
                        .eq("person_id", pid) \
                        .eq("frame_seq", frame_seq) \
                        .execute()

            yield sse_event("computing_biomechanics", "done",
                            f"Computed angles for {len(all_biomechanics)} persons",
                            pct=85, elapsed_s=round(time.time() - t0, 1))

            # ── 8. Flag ACL risk events ────────────────────
            yield sse_event("flagging_risks", "active",
                            "Detecting ACL risk events...", pct=88)

            from services.risk_detector import detect_risks

            all_risk_events = []
            for pid in active_person_ids:
                timeline = all_biomechanics.get(pid, [])
                if not timeline:
                    continue
                events = detect_risks(timeline, person_id=pid)
                all_risk_events.extend(events)

            # Store risk events
            risk_rows = []
            for event in all_risk_events:
                risk_rows.append({
                    "inference_run_id": run_id,
                    **event,
                })

            if risk_rows:
                for chunk_start in range(0, len(risk_rows), CHUNK_SIZE):
                    chunk = risk_rows[chunk_start:chunk_start + CHUNK_SIZE]
                    sb.table("risk_events").insert(chunk).execute()

            # Determine per-person risk levels for tracked_persons
            person_risk_levels = {}
            for event in all_risk_events:
                pid = event["person_id"]
                sev = event["severity"]
                current = person_risk_levels.get(pid, "none")
                severity_rank = {"none": 0, "low": 1, "medium": 2, "high": 3}
                if severity_rank.get(sev, 0) > severity_rank.get(current, 0):
                    person_risk_levels[pid] = sev

            # Update tracked persons with risk levels
            for pid, risk_level in person_risk_levels.items():
                sb.table("tracked_persons").update(
                    {"risk_level": risk_level}
                ).eq("inference_run_id", run_id).eq("person_id", pid).execute()

            yield sse_event("flagging_risks", "done",
                            f"Found {len(all_risk_events)} risk events",
                            pct=90, elapsed_s=round(time.time() - t0, 1))

            # ── 8.5. Detect person-to-person interactions ──
            if num_persons > 1:
                yield sse_event("detecting_interactions", "active",
                                "Analyzing person-to-person interactions...", pct=91)

                from services.interaction_detector import detect_interactions

                # Get fps from clip data
                clip_fps = clip.data.get("recording_fps", 24.0) or 24.0

                interaction_events = detect_interactions(person_frame_joints, fps=clip_fps)

                # Mark events where proximity coincides with biomechanical risk
                risk_frames = set()
                for rev in all_risk_events:
                    risk_frames.add((rev["person_id"], rev["frame_seq"]))

                interaction_rows = []
                for ie in interaction_events:
                    concurrent = (
                        (ie["person_a_id"], ie["frame_seq"]) in risk_frames or
                        (ie["person_b_id"], ie["frame_seq"]) in risk_frames
                    )
                    interaction_rows.append({
                        "inference_run_id": run_id,
                        "risk_concurrent": concurrent,
                        **ie,
                    })

                if interaction_rows:
                    for chunk_start in range(0, len(interaction_rows), CHUNK_SIZE):
                        chunk = interaction_rows[chunk_start:chunk_start + CHUNK_SIZE]
                        sb.table("interaction_events").insert(chunk).execute()

                n_close = sum(1 for ie in interaction_events if ie["phase"] in ("contact", "close", "approaching"))
                yield sse_event("detecting_interactions", "done",
                                f"Found {n_close} close interactions across {len(interaction_events)} pair-frames",
                                pct=93, elapsed_s=round(time.time() - t0, 1))
            else:
                yield sse_event("detecting_interactions", "done",
                                "Single person — no interactions to detect", pct=93)

            # ── 9. Finalize ────────────────────────────────
            total_latency_ms = int((time.time() - t0) * 1000)

            # Update inference run as complete
            sb.table("inference_runs").update({
                "status": "done",
                "extraction_id": extraction_id,
                "frames_processed": total_frames,
                "persons_detected": num_persons,
                "total_latency_ms": total_latency_ms,
            }).eq("id", run_id).execute()

            # Store shared faces data in storage (for 3D viewer)
            if shared_faces:
                import json as _json
                faces_json = _json.dumps(shared_faces).encode()
                faces_path = f"{clip_id}/{run_id}/faces.json"
                upload_to_storage("meshes", faces_path, faces_json, "application/json")

            yield sse_event("complete", "done", "Inference pipeline complete", pct=100,
                            elapsed_s=round(time.time() - t0, 1),
                            data={
                                "inference_run_id": run_id,
                                "persons": num_persons,
                                "frames": total_frames,
                                "risk_events": len(all_risk_events),
                                "latency_ms": total_latency_ms,
                            })

        except Exception as e:
            logger.exception(f"Inference pipeline failed for clip {clip_id}")
            # Mark run as failed
            try:
                sb.table("inference_runs").update(
                    {"status": "error"}
                ).eq("id", run_id).execute()
            except Exception:
                pass
            yield sse_event("error", "error", f"Pipeline failed: {str(e)[:300]}",
                            elapsed_s=round(time.time() - t0, 1))

    return StreamingResponse(generate(), media_type="text/event-stream")


# ── Inference Run Metadata ──────────────────────────────────

@app.get("/inference/{run_id}")
async def get_inference_run(run_id: str):
    """Get inference run metadata and summary stats."""
    sb = get_supabase()

    try:
        result = sb.table("inference_runs").select("*").eq("id", run_id).single().execute()
    except Exception:
        raise HTTPException(404, f"Inference run {run_id} not found")

    if not result.data:
        raise HTTPException(404, f"Inference run {run_id} not found")

    run_data = result.data

    # Clean response
    run_data.pop("mesh_faces", None)  # legacy, now in storage

    return run_data


# ── Tracked Persons ─────────────────────────────────────────

# ── Interactions ──────────────────────────────────────────

@app.get("/inference/{run_id}/interactions")
async def get_interactions(
    run_id: str,
    person_a: Optional[int] = Query(None),
    person_b: Optional[int] = Query(None),
    phase: Optional[str] = Query(None, description="Filter by phase: approaching, contact, close, separating, neutral"),
):
    """Get person-to-person interaction events for an inference run."""
    sb = get_supabase()
    query = (
        sb.table("interaction_events")
        .select("*")
        .eq("inference_run_id", run_id)
        .order("frame_seq")
    )
    if person_a is not None:
        query = query.eq("person_a_id", person_a)
    if person_b is not None:
        query = query.eq("person_b_id", person_b)
    if phase:
        query = query.eq("phase", phase)

    result = query.execute()
    return {"events": result.data}


@app.get("/inference/{run_id}/persons")
async def get_tracked_persons(run_id: str):
    """Get all tracked persons for an inference run."""
    sb = get_supabase()

    result = (
        sb.table("tracked_persons")
        .select("*")
        .eq("inference_run_id", run_id)
        .order("person_id")
        .execute()
    )

    return {"persons": result.data}


# ── Bounding Boxes (lightweight) ───────────────────────────

@app.get("/inference/{run_id}/bboxes")
async def get_bboxes(run_id: str):
    """Return all bounding box data per person per frame (no joint positions)."""
    sb = get_supabase()
    result = (
        sb.table("mesh_frames")
        .select("person_id, frame_seq, bbox_x1, bbox_y1, bbox_x2, bbox_y2, detection_confidence")
        .eq("inference_run_id", run_id)
        .order("frame_seq")
        .execute()
    )
    return {"bboxes": result.data}


# ── Person Update ─────────────────────────────────────────

@app.patch("/inference/{run_id}/persons/{person_id}")
async def update_person(run_id: str, person_id: int, body: dict = Body(...)):
    """Update a tracked person's label, team, or color."""
    sb = get_supabase()
    allowed = {k: body[k] for k in ("label", "team", "color") if k in body}
    if not allowed:
        raise HTTPException(400, "No updatable fields provided")
    sb.table("tracked_persons").update(allowed) \
        .eq("inference_run_id", run_id).eq("person_id", person_id).execute()
    return {"status": "ok"}


# ── Biomechanics Timeline ──────────────────────────────────

@app.get("/inference/{run_id}/biomechanics")
async def get_biomechanics(
    run_id: str,
    person_id: Optional[int] = Query(None, description="Filter by person ID"),
):
    """Get joint angle timeseries for an inference run."""
    sb = get_supabase()

    query = (
        sb.table("mesh_frames")
        .select("*")
        .eq("inference_run_id", run_id)
        .order("frame_seq")
    )

    if person_id is not None:
        query = query.eq("person_id", person_id)

    result = query.execute()

    # Include threshold info for UI rendering
    from services.risk_detector import get_thresholds
    thresholds = get_thresholds()

    # Group by person_id if no specific person requested
    if person_id is not None:
        return {
            "person_id": person_id,
            "frames": result.data,
            "thresholds": thresholds,
        }
    else:
        # Group frames by person
        by_person = {}
        for row in result.data:
            pid = row.get("person_id", 0)
            if pid not in by_person:
                by_person[pid] = []
            by_person[pid].append(row)

        return {
            "persons": {str(pid): frames for pid, frames in by_person.items()},
            "thresholds": thresholds,
        }


# ── Risk Events ─────────────────────────────────────────────

@app.get("/inference/{run_id}/risks")
async def get_risk_events(
    run_id: str,
    person_id: Optional[int] = Query(None, description="Filter by person ID"),
    severity: Optional[str] = Query(None, description="Filter by severity: low, medium, high"),
):
    """Get ACL risk events for an inference run."""
    sb = get_supabase()

    query = (
        sb.table("risk_events")
        .select("*")
        .eq("inference_run_id", run_id)
        .order("frame_seq")
    )

    if person_id is not None:
        query = query.eq("person_id", person_id)
    if severity is not None:
        query = query.eq("severity", severity)

    result = query.execute()

    return {"events": result.data}


# ── Mesh Data (for 3D viewer) ──────────────────────────────

@app.get("/inference/{run_id}/mesh")
async def get_mesh_data(
    run_id: str,
    person_id: Optional[int] = Query(None, description="Filter by person ID"),
    frame_seq: Optional[int] = Query(None, description="Specific frame sequence number"),
):
    """
    Get mesh data for the Three.js 3D viewer.

    If both person_id and frame_seq are specified, returns a single mesh frame
    with full vertex data. Otherwise returns lightweight timeline data
    (cam_t + joint_positions, no vertices).
    """
    sb = get_supabase()

    # Get shared faces from storage
    run_result = sb.table("inference_runs").select("clip_id").eq("id", run_id).single().execute()
    if not run_result.data:
        raise HTTPException(404, f"Inference run {run_id} not found")

    faces = []
    try:
        faces_bytes = download_from_storage("meshes", f"{run_result.data['clip_id']}/{run_id}/faces.json")
        faces = json.loads(faces_bytes)
    except Exception:
        pass

    # Query mesh frames
    query = (
        sb.table("mesh_frames")
        .select("*")
        .eq("inference_run_id", run_id)
        .order("frame_seq")
    )

    if person_id is not None:
        query = query.eq("person_id", person_id)
    if frame_seq is not None:
        query = query.eq("frame_seq", frame_seq)

    result = query.execute()

    if not result.data:
        raise HTTPException(404, "No mesh data found for the given parameters")

    # Single frame request — return full data including vertices
    if person_id is not None and frame_seq is not None:
        frame = result.data[0]

        # Try to load vertices from storage
        vertices = []
        verts_path = frame.get("vertices_path")
        if verts_path:
            try:
                verts_bytes = download_from_storage("meshes", verts_path)
                vertices = json.loads(verts_bytes)
            except Exception:
                pass

        return {
            "person_id": frame.get("person_id"),
            "frame_seq": frame.get("frame_seq"),
            "cam_t": frame.get("cam_t"),
            "focal_length": frame.get("focal_length"),
            "vertices": vertices,
            "faces": faces,
            "joint_positions": frame.get("joint_positions"),
        }

    # Timeline request — lightweight data for scrubbing
    timeline = []
    for frame in result.data:
        timeline.append({
            "person_id": frame.get("person_id"),
            "frame_seq": frame.get("frame_seq"),
            "timestamp_s": frame.get("timestamp_s"),
            "cam_t": frame.get("cam_t"),
            "focal_length": frame.get("focal_length"),
            "bbox": frame.get("bbox"),
            "joint_positions": frame.get("joint_positions"),
        })

    return {
        "timeline": timeline,
        "faces": faces,
    }


# ══════════════════════════════════════════════════════════════
# Phase 4 — AI Insights (Claude)
# ══════════════════════════════════════════════════════════════


@app.post("/inference/{run_id}/insights")
async def generate_ai_insights(run_id: str, body: dict = Body(default={})):
    """Generate AI-powered biomechanics insights using Claude."""

    person_ids = body.get("person_ids", [])
    model_name = body.get("model", "claude-sonnet-4-6")
    focus = body.get("focus", "acl_risk")

    async def generate():
        t0 = time.time()
        try:
            sb = get_supabase()

            yield sse_event("gathering", "active", "Collecting biomechanics data...")

            # Get clip info
            run = sb.table("inference_runs").select("*").eq("id", run_id).single().execute()
            if not run.data:
                yield sse_event("error", "error", "Inference run not found")
                return

            clip_id = run.data.get("clip_id", "")
            clip = sb.table("clips").select("sport").eq("clip_id", clip_id).single().execute()
            sport = clip.data.get("sport", "unknown") if clip.data else "unknown"

            # Get tracked persons
            persons_q = sb.table("tracked_persons").select("*").eq("inference_run_id", run_id).order("person_id").execute()

            if person_ids:
                persons_list = [p for p in persons_q.data if p["person_id"] in person_ids]
            else:
                persons_list = persons_q.data

            # Get biomechanics for each person
            persons_data = []
            for p in persons_list:
                pid = p["person_id"]
                bio = sb.table("mesh_frames").select("*").eq("inference_run_id", run_id).eq("person_id", pid).order("frame_seq").execute()
                persons_data.append({
                    "person_id": pid,
                    "label": p.get("label", f"Person {pid}"),
                    "timeline": bio.data,
                })

            # Get risk events
            risks = sb.table("risk_events").select("*").eq("inference_run_id", run_id).order("frame_seq").execute()
            risk_events = risks.data

            yield sse_event("analyzing", "active",
                            f"Claude is analyzing {len(persons_data)} person(s)...",
                            pct=30, elapsed_s=round(time.time() - t0, 1))

            # Call Claude (async to avoid blocking event loop)
            from services.insights_service import generate_insights
            result = await generate_insights(
                sport=sport,
                persons_data=persons_data,
                risk_events=risk_events,
                focus=focus,
                model=model_name,
            )

            # Store insight
            insight_id = str(uuid.uuid4())
            sb.table("analysis_insights").insert({
                "id": insight_id,
                "inference_run_id": run_id,
                "clip_id": clip_id,
                "person_ids": [p["person_id"] for p in persons_data],
                "model_name": result.get("model_name", model_name),
                "movement_summary": result.get("movement_summary"),
                "risk_assessment": result.get("risk_assessment"),
                "risk_level": result.get("risk_level", "unknown"),
                "key_moments": result.get("key_moments", []),
                "shoe_interaction_notes": result.get("shoe_interaction_notes"),
                "training_recommendations": result.get("training_recommendations"),
                "raw_response": {"text": result.get("raw_response", "")},
                "input_tokens": result.get("input_tokens"),
                "output_tokens": result.get("output_tokens"),
                "latency_ms": result.get("latency_ms"),
            }).execute()

            yield sse_event("complete", "done", "Insights generated", pct=100,
                            elapsed_s=round(time.time() - t0, 1),
                            data={
                                "insight_id": insight_id,
                                "risk_level": result.get("risk_level"),
                                "movement_summary": result.get("movement_summary"),
                                "risk_assessment": result.get("risk_assessment"),
                                "shoe_interaction_notes": result.get("shoe_interaction_notes"),
                                "training_recommendations": result.get("training_recommendations"),
                                "key_moments": result.get("key_moments", []),
                            })
        except Exception as e:
            logger.exception("Insights generation failed")
            yield sse_event("error", "error", f"Insights generation failed: {str(e)[:300]}")

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.get("/inference/{run_id}/insights")
async def get_insights(run_id: str):
    """Get all AI-generated insights for an inference run."""
    sb = get_supabase()
    result = sb.table("analysis_insights").select("*").eq("inference_run_id", run_id).order("created_at", desc=True).execute()
    return {"insights": result.data}


# ── ACL Pilot (local file-based, no Supabase) ────────────────────────────────
#
# After running acl_soccer_minimal_pipeline.py on the remote GPU and rsyncing
# results back, these routes serve the data directly from the local output dir
# so the ACL Pilot viewer page can work without any database.
#
# Set ACL_PILOT_OUTPUT_DIR to wherever results are stored locally.
# Default: ../results/acl_soccer_minimal (relative to the backend/ folder).

import pathlib

_ACL_PILOT_DIR = pathlib.Path(
    os.getenv("ACL_PILOT_OUTPUT_DIR", str(pathlib.Path(__file__).parent.parent / "results" / "acl_soccer_minimal"))
)
# Directory that holds the original source videos on this Mac.
_ACL_PILOT_VIDEO_DIR = pathlib.Path(
    os.getenv("ACL_PILOT_VIDEO_DIR", str(pathlib.Path(__file__).parent.parent / "test_clips" / "acl_soccer"))
)


def _acl_run_dir(clip_name: str) -> pathlib.Path:
    d = _ACL_PILOT_DIR / clip_name
    if not d.exists():
        raise HTTPException(404, f"ACL pilot run not found: {clip_name}")
    return d


# ── Person detection (local YOLO — runs on Mac, no GPU needed) ──

_yolo_model = None

def _get_yolo():
    global _yolo_model
    if _yolo_model is None:
        from ultralytics import YOLO
        _yolo_model = YOLO("yolo11n.pt")
    return _yolo_model


from pydantic import BaseModel

class DetectRequest(BaseModel):
    video_path: str
    frame_number: int = 0


def _resolve_video_path(video_ref: str) -> str:
    """Resolve a video reference to a local file path.

    Accepts: absolute path, ACL pilot filename, or Supabase clip_id.
    For Supabase clips, downloads to a temp file (cached for the session).
    """
    if os.path.isfile(video_ref):
        return video_ref

    clip_path = _ACL_PILOT_VIDEO_DIR / video_ref
    if clip_path.exists():
        return str(clip_path)

    # Try as a Supabase clip_id — download to temp cache
    try:
        sb = get_supabase()
        clip = sb.table("clips").select("storage_path, filename").eq("clip_id", video_ref).single().execute()
        if clip.data and clip.data.get("storage_path"):
            cache_dir = pathlib.Path(tempfile.gettempdir()) / "athlense_video_cache"
            cache_dir.mkdir(exist_ok=True)
            cached = cache_dir / f"{video_ref}.mp4"
            if not cached.exists():
                logger.info(f"Downloading Supabase clip {video_ref} to {cached}")
                video_bytes = download_from_storage("videos", clip.data["storage_path"])
                cached.write_bytes(video_bytes)
            return str(cached)
    except Exception as e:
        logger.warning(f"Supabase clip lookup failed for {video_ref}: {e}")

    raise HTTPException(404, f"Video not found: {video_ref}")


@app.post("/acl-pilot/detect")
async def acl_pilot_detect_persons(req: DetectRequest):
    """Run YOLO person detection on a single video frame. Returns bboxes for all detected people.

    Runs locally on Mac (~100-200ms). No GPU required.
    """
    import cv2 as _cv2

    video_path = _resolve_video_path(req.video_path)

    cap = _cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise HTTPException(400, f"Cannot open video: {video_path}")

    total_frames = int(cap.get(_cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(_cv2.CAP_PROP_FPS)
    frame_num = min(req.frame_number, max(total_frames - 1, 0))
    cap.set(_cv2.CAP_PROP_POS_FRAMES, frame_num)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        raise HTTPException(400, f"Cannot read frame {frame_num}")

    h, w = frame.shape[:2]

    try:
        model = _get_yolo()
        results = model(frame, classes=[0], verbose=False)  # class 0 = person
    except Exception as e:
        logger.exception("YOLO detection failed")
        raise HTTPException(500, f"Detection failed: {e}")

    detections = []
    for r in results:
        for i, box in enumerate(r.boxes):
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            if conf < 0.3:
                continue
            detections.append({
                "person_idx": i,
                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "confidence": round(conf, 3),
            })

    detections.sort(key=lambda d: d["confidence"], reverse=True)
    for i, d in enumerate(detections):
        d["person_idx"] = i

    return {
        "frame_number": frame_num,
        "img_w": w,
        "img_h": h,
        "fps": fps,
        "total_frames": total_frames,
        "detections": detections,
    }


class AnalyzeRequest(BaseModel):
    video_path: str
    bboxes: list[list[float]]  # [[x1,y1,x2,y2], ...]
    num_frames: int = 30
    start_frame: int = 0
    # Merged flow: anchor frame (in ORIGINAL video coordinates) where the user
    # paused and clicked the bboxes. Backend maps this to the closest seq in
    # the extracted frames and passes it to SAM 2 video predictor.
    anchor_frame: int | None = None
    use_sam2_video: bool = True
    ablation: bool = False


@app.post("/acl-pilot/analyze")
async def acl_pilot_analyze(req: AnalyzeRequest):
    """Run SAM3D analysis on a video with pre-selected person bboxes.

    Streams SSE progress events. Extracts frames, runs inference per-frame
    with bboxes, computes biomechanics, saves to ACL pilot output dir.
    """
    async def generate():
        t0 = time.time()
        try:
            import cv2 as _cv2
            import numpy as _np

            # ── Resolve video path (supports absolute paths, ACL pilot filenames, and Supabase clip IDs) ──
            try:
                video_path = _resolve_video_path(req.video_path)
            except HTTPException:
                yield sse_event("error", "error", f"Video not found: {req.video_path}")
                return

            cap = _cv2.VideoCapture(video_path)
            if not cap.isOpened():
                yield sse_event("error", "error", f"Cannot open video: {video_path}")
                return

            total_video_frames = int(cap.get(_cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(_cv2.CAP_PROP_FPS) or 30.0
            cap.release()

            clip_name = pathlib.Path(video_path).stem.replace(" ", "_")
            yield sse_event("init", "active",
                            f"Analyzing {clip_name} ({req.num_frames} frames, {len(req.bboxes)} players)",
                            pct=2, elapsed_s=round(time.time() - t0, 1))

            # ── Extract frames uniformly ──
            yield sse_event("extracting", "active", "Extracting frames from video...", pct=5,
                            elapsed_s=round(time.time() - t0, 1))

            end_frame = min(req.start_frame + total_video_frames - 1, total_video_frames - 1)
            frame_step = max(1, (end_frame - req.start_frame) // max(req.num_frames - 1, 1))
            frame_indices = list(range(req.start_frame, end_frame + 1, frame_step))[:req.num_frames]

            frames_bgr = []
            cap = _cv2.VideoCapture(video_path)
            for fidx in frame_indices:
                cap.set(_cv2.CAP_PROP_POS_FRAMES, fidx)
                ret, frame = cap.read()
                if ret:
                    frames_bgr.append((fidx, frame))
            cap.release()

            if not frames_bgr:
                yield sse_event("error", "error", "Could not read any frames from video")
                return

            yield sse_event("extracting", "done",
                            f"{len(frames_bgr)} frames extracted",
                            pct=10, elapsed_s=round(time.time() - t0, 1))

            # ── Write frames to temp dir for SSH pipeline ──
            import tempfile as _tempfile
            from services.ssh_sam3d import run_ssh_inference, _gpu_lock, deploy_script

            local_frame_dir = _tempfile.mkdtemp(prefix="athlense_frames_")
            n_total = len(frames_bgr)

            for seq_i, (fidx, frame_bgr) in enumerate(frames_bgr):
                ts = round(fidx / fps, 3)
                fname = f"frame_{seq_i:05d}_{ts:.3f}.jpg"
                _cv2.imwrite(
                    os.path.join(local_frame_dir, fname),
                    frame_bgr, [_cv2.IMWRITE_JPEG_QUALITY, 95],
                )

            yield sse_event("extracting", "done",
                            f"Wrote {n_total} frames to staging dir",
                            pct=15, elapsed_s=round(time.time() - t0, 1))

            # ── Run SSH SAM3D pipeline ──
            yield sse_event("inferring", "active",
                            f"Starting remote SAM 3D-Body inference ({n_total} frames)...",
                            pct=16, elapsed_s=round(time.time() - t0, 1))

            deploy_script()

            progress_queue: asyncio.Queue = asyncio.Queue()

            def _on_progress(step: str, cur: int, tot: int, detail: str):
                try:
                    progress_queue.put_nowait((step, cur, tot, detail))
                except asyncio.QueueFull:
                    pass

            # Resolve user's anchor frame (original-video coords) → seq-index
            # within the extracted frame set we actually shipped to the GPU.
            anchor_seq = None
            if req.anchor_frame is not None and frame_indices:
                anchor_seq = min(
                    range(len(frame_indices)),
                    key=lambda i: abs(frame_indices[i] - req.anchor_frame),
                )

            use_sam2 = bool(req.use_sam2_video and req.bboxes)

            loop = asyncio.get_event_loop()
            ssh_task = loop.run_in_executor(
                None,
                lambda: run_ssh_inference(
                    local_frame_dir=local_frame_dir,
                    bboxes=req.bboxes if req.bboxes else None,
                    fps=fps,
                    on_progress=_on_progress,
                    anchor_frame_seq=anchor_seq,
                    use_sam2_video=use_sam2,
                    ablation=req.ablation,
                ),
            )

            while not ssh_task.done():
                try:
                    step, cur, tot, detail = await asyncio.wait_for(
                        progress_queue.get(), timeout=2.0
                    )
                    # Merged flow has two inference sub-phases; legacy has one.
                    if step == "sam2_tracking":
                        pct = 16 + int((cur / max(tot, 1)) * 25)   # 16..41
                    elif step == "sam3d_inferring":
                        pct = 41 + int((cur / max(tot, 1)) * 35)   # 41..76
                    elif step == "inferring":
                        pct = 16 + int((cur / max(tot, 1)) * 60)   # legacy
                    elif step == "uploading":
                        pct = 10 + int((cur / max(tot, 1)) * 5)
                    elif step == "downloading":
                        pct = 80 + int((cur / max(tot, 1)) * 10)
                    else:
                        pct = 50
                    yield sse_event(step, "active", detail,
                                    pct=pct, elapsed_s=round(time.time() - t0, 1))
                except asyncio.TimeoutError:
                    pass

            results_dict, overlay_bytes, frames_tar_bytes = await ssh_task

            import shutil as _shutil
            _shutil.rmtree(local_frame_dir, ignore_errors=True)

            all_results = results_dict.get("frames", [])
            total_persons = sum(len(fr.get("persons", [])) for fr in all_results)

            yield sse_event("inferring", "done",
                            f"Inference + rendering complete — {total_persons} detections across {len(all_results)} frames",
                            pct=78, elapsed_s=round(time.time() - t0, 1))

            # ── Compute biomechanics ──
            yield sse_event("biomechanics", "active", "Computing joint angles & biomechanics...",
                            pct=80, elapsed_s=round(time.time() - t0, 1))

            timeline_records: list[dict] = []
            for fr in all_results:
                fidx = fr.get("frame_idx", fr.get("frame_index", 0))
                for person in fr.get("persons", []):
                    pi = person.get("person_id", 0)
                    joints = person.get("joint_positions", [])
                    metrics = _compute_basic_biomechanics(joints)
                    timeline_records.append({
                        "frame_idx": fidx,
                        "person_idx": pi,
                        "timestamp_s": fr.get("timestamp_s", round(fidx / fps, 3)),
                        "metrics": metrics,
                    })

            yield sse_event("biomechanics", "done",
                            f"Computed {len(timeline_records)} biomechanics records",
                            pct=84, elapsed_s=round(time.time() - t0, 1))

            # ── Detect risk events ──
            yield sse_event("risks", "active", "Flagging risk events...",
                            pct=86, elapsed_s=round(time.time() - t0, 1))

            risk_events = _flag_basic_risks(timeline_records)

            yield sse_event("risks", "done",
                            f"{len(risk_events)} risk events flagged",
                            pct=88, elapsed_s=round(time.time() - t0, 1))

            # ── Save results ──
            yield sse_event("saving", "active", "Saving results...",
                            pct=90, elapsed_s=round(time.time() - t0, 1))

            out_dir = _ACL_PILOT_DIR / clip_name
            out_dir.mkdir(parents=True, exist_ok=True)

            # Compute summary biomechanics for run_data
            all_valgus = []
            all_flexion = []
            for rec in timeline_records:
                m = rec["metrics"]
                for side in ("knee_valgus_l", "knee_valgus_r"):
                    v = m.get(side)
                    if v is not None:
                        all_valgus.append(v)
                for side in ("knee_flexion_l", "knee_flexion_r"):
                    v = m.get(side)
                    if v is not None:
                        all_flexion.append(v)

            peak_knee_valgus = round(max(all_valgus), 1) if all_valgus else None
            min_knee_flexion = round(min(all_flexion), 1) if all_flexion else None

            has_rendered = overlay_bytes is not None and len(overlay_bytes) > 1000
            if has_rendered:
                rendered_video_path = out_dir / "rendered_video.mp4"
                rendered_video_path.write_bytes(overlay_bytes)

            # Extract per-frame artifact tar (merged pipeline only).
            # Layout after extraction: out_dir/frames/<NNNNN>/{input,yolo_bboxes,
            # mask_overlay,mesh_overlay,side_by_side}.jpg + mask_*.png
            frame_artifacts: list[dict] = []
            if frames_tar_bytes:
                import io as _io
                import tarfile as _tarfile
                # Wipe any stale frames dir before extracting (previous run's artifacts)
                stale_frames = out_dir / "frames"
                if stale_frames.exists():
                    _shutil.rmtree(stale_frames, ignore_errors=True)
                try:
                    with _tarfile.open(fileobj=_io.BytesIO(frames_tar_bytes), mode="r|") as tar:
                        tar.extractall(path=out_dir)
                    logger.info("Extracted per-frame artifacts to %s/frames", out_dir)
                except Exception as e:
                    logger.warning("Failed to extract frames tar: %s", e)

            # Record artifact manifest in run_data so the UI can discover frames.
            for fr in all_results:
                arts = fr.get("artifacts") or {}
                if not arts:
                    continue
                frame_artifacts.append({
                    "seq": int(fr.get("frame_index", fr.get("frame_idx", 0))),
                    "artifacts": arts,
                })

            # Build per-frame tracking data (bbox per person per frame)
            tracking: list[dict] = []
            for fr in all_results:
                fidx = fr.get("frame_idx", fr.get("frame_index", 0))
                ts = fr.get("timestamp_s", round(fidx / fps, 3))
                for person in fr.get("persons", []):
                    bbox = person.get("bbox", [0, 0, 0, 0])
                    tracking.append({
                        "frame_idx": fidx,
                        "person_idx": person.get("person_id", 0),
                        "timestamp_s": ts,
                        "bbox": [round(float(v), 1) for v in bbox],
                        "confidence": person.get("confidence", 0),
                    })

            tracker_health = results_dict.get("tracker_health") or {}

            run_data = {
                "clip_name": clip_name,
                "video_path": video_path,
                "local_video_path": video_path,
                "num_frames": len(frames_bgr),
                "num_persons": len(req.bboxes),
                "bboxes": req.bboxes,
                "fps": fps,
                "window_frames": f"{frame_indices[0]}:{frame_indices[-1]}",
                "fit_quality": "usable",
                "scenario_tag": "multi_person",
                "risk_event_count": len(risk_events),
                "peak_knee_valgus": peak_knee_valgus,
                "min_knee_flexion": min_knee_flexion,
                "timeline": timeline_records,
                "risk_events": risk_events,
                "tracking": tracking,
                "has_rendered_video": has_rendered,
                # Merged pipeline additions — pre-existing runs keep these empty/null.
                "pipeline": results_dict.get("model_name", "sam3d_body"),
                "frame_artifacts": frame_artifacts,
                "tracker_health": tracker_health,
            }
            (out_dir / "run_data.json").write_text(json.dumps(run_data, default=str), encoding="utf-8")

            # Save biomechanics
            bio_frames = []
            for rec in timeline_records:
                m = rec["metrics"]
                bio_frames.append({
                    "frame_idx": rec["frame_idx"],
                    "person_idx": rec["person_idx"],
                    "timestamp_s": rec["timestamp_s"],
                    "knee_valgus_l": m.get("knee_valgus_l"),
                    "knee_valgus_r": m.get("knee_valgus_r"),
                    "knee_flexion_l": m.get("knee_flexion_l"),
                    "knee_flexion_r": m.get("knee_flexion_r"),
                    "hip_abduction_l": m.get("hip_abduction_l"),
                    "hip_abduction_r": m.get("hip_abduction_r"),
                    "trunk_lateral_flexion": m.get("trunk_lateral_flexion"),
                })
            (out_dir / "biomechanics.json").write_text(json.dumps({"frames": bio_frames}), encoding="utf-8")
            (out_dir / "risk_events.json").write_text(json.dumps({"events": risk_events}), encoding="utf-8")

            yield sse_event("saving", "done", "Results saved", pct=95,
                            elapsed_s=round(time.time() - t0, 1))

            yield sse_event("complete", "done",
                            f"Analysis complete — {clip_name}",
                            pct=100, elapsed_s=round(time.time() - t0, 1),
                            data={"clip_name": clip_name})

        except Exception as e:
            logger.exception("ACL pilot analysis failed")
            yield sse_event("error", "error", f"Analysis failed: {str(e)[:300]}",
                            elapsed_s=round(time.time() - t0, 1))

    return StreamingResponse(generate(), media_type="text/event-stream")


def _project_verts_2d(vertices, cam_t, focal_length, img_w, img_h):
    """Project 3D vertices to 2D (matches Renderer conventions)."""
    cx, cy = img_w / 2.0, img_h / 2.0
    if hasattr(vertices, "tolist"):
        vertices = vertices.tolist()
    if hasattr(cam_t, "tolist"):
        cam_t = cam_t.tolist()
    tx, ty, tz = float(cam_t[0]), float(cam_t[1]), float(cam_t[2])
    projected = []
    for v in vertices:
        z = v[2] + tz
        if z < 0.01:
            z = 0.01
        px = focal_length * (v[0] + tx) / z + cx
        py = focal_length * (-v[1] - ty) / z + cy
        projected.append([round(px, 1), round(py, 1)])
    return projected


def _compute_basic_biomechanics(joints):
    """Extract biomechanics from SAM3D MHR 3D joint positions.

    MHR joint ordering (from sam_3d_body/metadata/mhr70.py):
        5: left-shoulder, 6: right-shoulder
        9: left-hip, 10: right-hip
        11: left-knee, 12: right-knee
        13: left-ankle, 14: right-ankle
    """
    import numpy as _np
    if not joints or len(joints) < 15:
        return {
            "knee_flexion_l": None, "knee_flexion_r": None,
            "knee_valgus_l": None, "knee_valgus_r": None,
            "hip_abduction_l": None, "hip_abduction_r": None,
            "trunk_lateral_flexion": None,
        }
    jts = _np.array(joints) if not isinstance(joints, _np.ndarray) else joints

    def _angle(a, b, c):
        ba = _np.array(a) - _np.array(b)
        bc = _np.array(c) - _np.array(b)
        cos_a = _np.dot(ba, bc) / (max(_np.linalg.norm(ba), 1e-8) * max(_np.linalg.norm(bc), 1e-8))
        return float(_np.degrees(_np.arccos(_np.clip(cos_a, -1, 1))))

    def _valgus_angle(hip, knee, ankle):
        """Knee valgus: medial deviation of knee from hip-ankle line in frontal (X-Y) plane.

        Projects hip, knee, ankle into the frontal plane (X-Y), then measures
        how far the knee deviates medially from the straight hip-ankle line.
        Returns absolute deviation angle in degrees (0 = perfectly aligned).
        """
        h = _np.array([hip[0], hip[1]])
        k = _np.array([knee[0], knee[1]])
        a = _np.array([ankle[0], ankle[1]])
        ha = a - h
        hk = k - h
        ha_len = max(_np.linalg.norm(ha), 1e-8)
        proj_len = _np.dot(hk, ha) / ha_len
        proj_pt = h + (proj_len / ha_len) * ha
        deviation = _np.linalg.norm(k - proj_pt)
        ref_len = max(_np.linalg.norm(a - h), 1e-8)
        angle = float(_np.degrees(_np.arctan2(deviation, ref_len)))
        return round(angle, 1)

    try:
        L_HIP, R_HIP = 9, 10
        L_KNEE, R_KNEE = 11, 12
        L_ANKLE, R_ANKLE = 13, 14
        L_SHOULDER, R_SHOULDER = 5, 6

        knee_flexion_l = _angle(jts[L_HIP], jts[L_KNEE], jts[L_ANKLE])
        knee_flexion_r = _angle(jts[R_HIP], jts[R_KNEE], jts[R_ANKLE])

        knee_valgus_l = _valgus_angle(jts[L_HIP], jts[L_KNEE], jts[L_ANKLE])
        knee_valgus_r = _valgus_angle(jts[R_HIP], jts[R_KNEE], jts[R_ANKLE])

        hip_abduction_l = _angle(jts[R_HIP], jts[L_HIP], jts[L_KNEE])
        hip_abduction_r = _angle(jts[L_HIP], jts[R_HIP], jts[R_KNEE])

        # Trunk lateral flexion: angle between mid-shoulder→mid-hip and vertical
        mid_shoulder = (jts[L_SHOULDER] + jts[R_SHOULDER]) / 2
        mid_hip = (jts[L_HIP] + jts[R_HIP]) / 2
        trunk_vec = mid_shoulder - mid_hip
        trunk_xz = _np.array([trunk_vec[0], trunk_vec[2]])
        trunk_lat = float(_np.degrees(_np.arctan2(abs(trunk_xz[0]), max(abs(trunk_vec[1]), 1e-8))))

        return {
            "knee_flexion_l": round(knee_flexion_l, 1),
            "knee_flexion_r": round(knee_flexion_r, 1),
            "knee_valgus_l": knee_valgus_l,
            "knee_valgus_r": knee_valgus_r,
            "hip_abduction_l": round(hip_abduction_l, 1),
            "hip_abduction_r": round(hip_abduction_r, 1),
            "trunk_lateral_flexion": round(trunk_lat, 1),
        }
    except Exception:
        return {
            "knee_flexion_l": None, "knee_flexion_r": None,
            "knee_valgus_l": None, "knee_valgus_r": None,
            "hip_abduction_l": None, "hip_abduction_r": None,
            "trunk_lateral_flexion": None,
        }


def _flag_basic_risks(timeline_records):
    """Flag frames with potential risk based on biomechanics thresholds."""
    events = []
    for rec in timeline_records:
        m = rec["metrics"]
        kv_l = m.get("knee_valgus_l")
        kv_r = m.get("knee_valgus_r")
        kf_l = m.get("knee_flexion_l")
        kf_r = m.get("knee_flexion_r")
        reasons = []
        if kv_l is not None and kv_l > 12:
            reasons.append(f"knee_valgus_l={kv_l:.1f}°")
        if kv_r is not None and kv_r > 12:
            reasons.append(f"knee_valgus_r={kv_r:.1f}°")
        if kf_l is not None and kf_l < 30:
            reasons.append(f"knee_flexion_l={kf_l:.1f}°")
        if kf_r is not None and kf_r < 30:
            reasons.append(f"knee_flexion_r={kf_r:.1f}°")
        if reasons:
            events.append({
                "frame_idx": rec["frame_idx"],
                "person_idx": rec["person_idx"],
                "timestamp_s": rec["timestamp_s"],
                "severity": "high" if len(reasons) > 1 else "medium",
                "reasons": reasons,
            })
    return events


@app.get("/acl-pilot/runs")
async def acl_pilot_list_runs():
    """List all completed ACL pilot runs (one per clip sub-directory)."""
    if not _ACL_PILOT_DIR.exists():
        return {"runs": [], "output_dir": str(_ACL_PILOT_DIR)}

    runs = []
    for d in sorted(_ACL_PILOT_DIR.iterdir()):
        if not d.is_dir():
            continue
        run_file = d / "run_data.json"
        if not run_file.exists():
            continue
        try:
            data = json.loads(run_file.read_text(encoding="utf-8"))
            runs.append({
                "clip_name": d.name,
                "fit_quality": data.get("fit_quality"),
                "scenario_tag": data.get("scenario_tag"),
                "window_frames": data.get("window_frames"),
                "candidate_frame": data.get("candidate_frame"),
                "peak_knee_valgus": data.get("peak_knee_valgus"),
                "min_knee_flexion": data.get("min_knee_flexion"),
                "risk_event_count": data.get("risk_event_count", 0),
                "num_persons": data.get("num_persons", len(data.get("bboxes", []))),
                "bboxes": data.get("bboxes", []),
                "img_w": data.get("img_w", 640),
                "img_h": data.get("img_h", 360),
                "view_type": data.get("view_type"),
                "takeaway": data.get("takeaway"),
                "has_candidate_image": (d / "candidate_frame.jpg").exists(),
                "has_strip_image": (d / "contact_window_strip.jpg").exists(),
                "has_mesh": (d / "mesh").exists(),
                "has_rendered_video": (d / "rendered_video.mp4").exists(),
            })
        except Exception as exc:
            logger.warning("Could not read run_data.json for %s: %s", d.name, exc)

    return {"runs": runs, "output_dir": str(_ACL_PILOT_DIR)}


@app.get("/acl-pilot/runs/{clip_name}")
async def acl_pilot_run_detail(clip_name: str):
    """Full run_data.json for a single clip."""
    d = _acl_run_dir(clip_name)
    return json.loads((d / "run_data.json").read_text(encoding="utf-8"))


@app.get("/acl-pilot/runs/{clip_name}/biomechanics")
async def acl_pilot_biomechanics(clip_name: str):
    """Biomechanics timeline for a clip, grouped by person (from run_data.json)."""
    d = _acl_run_dir(clip_name)
    data = json.loads((d / "run_data.json").read_text(encoding="utf-8"))
    timeline = data.get("timeline", [])

    # Group by person, extract metrics from nested dict or top-level
    from collections import defaultdict
    by_person: dict[int, list] = defaultdict(list)
    for f in timeline:
        pid = f.get("person_idx", 0)
        m = f.get("metrics", f)  # metrics may be nested or flat
        by_person[pid].append({
            "frame_seq": f.get("frame_idx", f.get("frame_seq")),
            "timestamp_s": f.get("timestamp_s", 0.0),
            "knee_valgus_l": m.get("knee_valgus_l"),
            "knee_valgus_r": m.get("knee_valgus_r"),
            "knee_flexion_l": m.get("knee_flexion_l"),
            "knee_flexion_r": m.get("knee_flexion_r"),
            "hip_abduction_l": m.get("hip_abduction_l"),
            "trunk_lateral_flexion": m.get("trunk_lateral_flexion"),
        })

    persons = [
        {"person_id": pid, "frames": frames}
        for pid, frames in sorted(by_person.items())
    ]
    return {"persons": persons, "thresholds": {"knee_valgus": 12, "knee_flexion_low": 30}}


@app.get("/acl-pilot/runs/{clip_name}/risks")
async def acl_pilot_risks(clip_name: str):
    """Risk events for a clip (from run_data.json)."""
    d = _acl_run_dir(clip_name)
    data = json.loads((d / "run_data.json").read_text(encoding="utf-8"))
    return {"events": data.get("risk_events", [])}


@app.get("/acl-pilot/runs/{clip_name}/tracking")
async def acl_pilot_tracking(clip_name: str):
    """Per-frame per-person bounding boxes for tracked overlay."""
    d = _acl_run_dir(clip_name)
    data = json.loads((d / "run_data.json").read_text(encoding="utf-8"))
    return {"tracking": data.get("tracking", []), "fps": data.get("fps", 30.0),
            "img_w": data.get("img_w"), "img_h": data.get("img_h")}


@app.get("/acl-pilot/runs/{clip_name}/mesh-overlay")
async def acl_pilot_mesh_overlay(
    clip_name: str,
    frame_seq: int = Query(..., description="Frame sequence number"),
):
    """Return projected 2D mesh overlay data for a given frame — matches /inference/{run_id}/mesh-overlay shape."""
    d = _acl_run_dir(clip_name)
    mesh_file = d / "mesh" / f"frame_{frame_seq}.json"
    faces_file = d / "faces.json"

    if not mesh_file.exists():
        raise HTTPException(404, f"No mesh data for frame {frame_seq}")

    mesh = json.loads(mesh_file.read_text(encoding="utf-8"))
    faces = json.loads(faces_file.read_text(encoding="utf-8")) if faces_file.exists() else []

    return {
        "frame_seq": frame_seq,
        "img_w": mesh.get("img_w", 1920),
        "img_h": mesh.get("img_h", 1080),
        "faces": faces,
        "persons": [{
            "person_id": 0,
            "color": "#5b7fa6",
            "label": "Athlete",
            "vertices_2d": mesh.get("vertices_2d", []),
        }],
    }


@app.get("/acl-pilot/runs/{clip_name}/image/{filename}")
async def acl_pilot_image(clip_name: str, filename: str):
    """Serve a result image (candidate_frame.jpg, contact_window_strip.jpg)."""
    if ".." in filename or "/" in filename:
        raise HTTPException(400, "Invalid filename")
    d = _acl_run_dir(clip_name)
    fpath = d / filename
    if not fpath.exists():
        raise HTTPException(404, f"Image not found: {filename}")
    return FileResponse(str(fpath), media_type="image/jpeg")


@app.get("/acl-pilot/runs/{clip_name}/rendered-video")
async def acl_pilot_rendered_video(clip_name: str):
    """Stream the pre-rendered SAM3D 4-panel quad-view video for a clip."""
    d = _acl_run_dir(clip_name)
    vpath = d / "rendered_video.mp4"
    if not vpath.exists():
        raise HTTPException(404, "Rendered video not yet available — run the pipeline first")
    return FileResponse(str(vpath), media_type="video/mp4")


@app.get("/acl-pilot/runs/{clip_name}/frames")
async def acl_pilot_run_frames(clip_name: str):
    """List the per-frame pipeline-stage artifacts for a merged-pipeline run.

    Returns one entry per processed frame with URLs pointing at the single-file
    serve endpoint below. Only frames written by `_run_sam2_video_pipeline`
    populate the `frames/` directory — legacy runs return an empty list.
    """
    d = _acl_run_dir(clip_name)
    run_file = d / "run_data.json"
    manifest: list[dict] = []
    if run_file.exists():
        try:
            data = json.loads(run_file.read_text(encoding="utf-8"))
            manifest = data.get("frame_artifacts", []) or []
        except Exception:
            manifest = []

    frames_dir = d / "frames"
    if not manifest and frames_dir.is_dir():
        # Pre-schema runs: reconstruct from the filesystem.
        for sub in sorted(frames_dir.iterdir()):
            if not sub.is_dir():
                continue
            try:
                seq = int(sub.name)
            except ValueError:
                continue
            arts: dict[str, str | list[str]] = {}
            for name in ("input.jpg", "yolo_bboxes.jpg", "mask_overlay.jpg",
                         "mesh_overlay.jpg", "side_by_side.jpg"):
                if (sub / name).exists():
                    key = {
                        "input.jpg": "input",
                        "yolo_bboxes.jpg": "yolo",
                        "mask_overlay.jpg": "mask_overlay",
                        "mesh_overlay.jpg": "mesh",
                        "side_by_side.jpg": "side_by_side",
                    }[name]
                    arts[key] = f"frames/{sub.name}/{name}"
            masks = sorted(str(p.name) for p in sub.glob("mask_*.png"))
            if masks:
                arts["masks"] = [f"frames/{sub.name}/{m}" for m in masks]
            if arts:
                manifest.append({"seq": seq, "artifacts": arts})

    # Rewrite each artifact path into a full HTTP URL the browser can load.
    frames_out = []
    for entry in manifest:
        seq = int(entry.get("seq", 0))
        arts = entry.get("artifacts", {}) or {}
        urls: dict[str, str | list[str]] = {}
        for key, rel in arts.items():
            if isinstance(rel, list):
                urls[key] = [
                    f"/acl-pilot/runs/{clip_name}/frame/{seq}/{pathlib.Path(r).name}"
                    for r in rel
                ]
            elif isinstance(rel, str):
                urls[key] = f"/acl-pilot/runs/{clip_name}/frame/{seq}/{pathlib.Path(rel).name}"
        frames_out.append({"seq": seq, "urls": urls})

    return {"clip_name": clip_name, "frame_count": len(frames_out), "frames": frames_out}


_FRAME_ARTIFACT_ALLOWED_EXT = {".jpg", ".jpeg", ".png"}


@app.get("/acl-pilot/runs/{clip_name}/frame/{seq}/{name}")
async def acl_pilot_frame_artifact(clip_name: str, seq: int, name: str):
    """Serve one per-frame artifact (input.jpg, yolo_bboxes.jpg, mask_<p>.png, etc)."""
    if not (0 <= seq < 100000):
        raise HTTPException(400, "Invalid seq")
    if "/" in name or ".." in name or name.startswith("."):
        raise HTTPException(400, "Invalid artifact name")
    suffix = pathlib.Path(name).suffix.lower()
    if suffix not in _FRAME_ARTIFACT_ALLOWED_EXT:
        raise HTTPException(400, "Unsupported artifact type")

    d = _acl_run_dir(clip_name)
    fpath = d / "frames" / f"{seq:05d}" / name
    if not fpath.exists():
        raise HTTPException(404, f"Artifact not found: {name}")

    media_type = "image/png" if suffix == ".png" else "image/jpeg"
    return FileResponse(str(fpath), media_type=media_type)


@app.get("/acl-pilot/video/{clip_name}")
async def acl_pilot_video(clip_name: str):
    """Stream source video for a clip.

    Looks for local_video_path in run_data.json first, then falls back to
    scanning ACL_PILOT_VIDEO_DIR for a filename containing the clip name.
    """
    # Try run_data.json for an explicit local path
    local_path: pathlib.Path | None = None
    run_dir = _ACL_PILOT_DIR / clip_name
    if run_dir.exists():
        run_file = run_dir / "run_data.json"
        if run_file.exists():
            data = json.loads(run_file.read_text(encoding="utf-8"))
            lp = data.get("local_video_path")
            if lp and pathlib.Path(lp).exists():
                local_path = pathlib.Path(lp)

    # Fallback: scan video dir for a file whose stem contains a fragment of the clip name
    if local_path is None and _ACL_PILOT_VIDEO_DIR.exists():
        fragment = clip_name.replace("_", " ").split()[0].lower()
        for f in _ACL_PILOT_VIDEO_DIR.iterdir():
            if f.suffix.lower() == ".mp4" and fragment in f.name.lower():
                local_path = f
                break

    if local_path is None or not local_path.exists():
        raise HTTPException(404, f"No local video found for {clip_name}")

    return FileResponse(str(local_path), media_type="video/mp4")


@app.get("/serve-local-video")
async def serve_local_video(path: str = Query(...)):
    """Serve a local video file by absolute path (dev only)."""
    p = pathlib.Path(path)
    if not p.exists():
        raise HTTPException(404, f"File not found: {path}")
    mt = "video/mp4" if p.suffix.lower() == ".mp4" else "video/webm"
    return FileResponse(str(p), media_type=mt)


# Pipeline-stage sweep endpoints removed 2026-04-16. Replaced by the merged
# flow's per-frame artifacts served at /acl-pilot/runs/{clip_name}/frames +
# /acl-pilot/runs/{clip_name}/frame/{seq}/{name}.
# The following files were orphaned by this removal and can be deleted:
#   backend/services/stages_service.py
#   backend/scripts/per_frame_sweep.py  (still useful as research-only tool)
#   athlense-app/src/app/stages/           (entire Next.js route)
# The Supabase `stage_frames` table + `stages` bucket are no longer written to.
