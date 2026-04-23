"""Per-run per-frame pipeline-stage sweep.

Runs the YOLO + SAM2 + SAM 3D-Body sweep on the remote GPU for every extracted
frame of an inference run, uploads the resulting images to Supabase storage,
and inserts one `stage_frames` row per processed frame.

The remote heavy-lifting reuses the existing `backend/scripts/per_frame_sweep.py`
script, which we transfer into the job directory alongside the frames.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Callable, Optional

from services.storage import get_supabase, upload_to_storage, download_from_storage

logger = logging.getLogger(__name__)

SAM3D_HOST = os.environ.get("SAM3D_HOST", "172.24.56.10")
SAM3D_USER = os.environ.get("SAM3D_USER", "cmumbl")
SAM3D_PASSWORD = os.environ.get("SAM3D_PASSWORD", "cmumbl")
SAM3D_CONDA_ENV = os.environ.get("SAM3D_CONDA_ENV", "sam_3d_body")
SAM3D_CONDA_PATH = os.environ.get(
    "SAM3D_CONDA_PATH", "/home/cmumbl/Software/anaconda3/bin/conda",
)
SAM3D_WORK_DIR = os.environ.get("SAM3D_WORK_DIR", "/tmp/athlense-jobs")
SWEEP_REMOTE_SCRIPT = os.environ.get(
    "SWEEP_REMOTE_SCRIPT",
    "/home/cmumbl/Code/athlense-scripts/per_frame_sweep.py",
)

STAGES_BUCKET = "stages"

ProgressCallback = Callable[[int, int, str], None]
_noop_progress: ProgressCallback = lambda cur, tot, detail: None


def _ssh_cmd() -> list[str]:
    args = [
        "ssh", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=10",
        f"{SAM3D_USER}@{SAM3D_HOST}",
    ]
    if SAM3D_PASSWORD:
        return ["sshpass", "-p", SAM3D_PASSWORD] + args
    return args


def deploy_sweep_script() -> None:
    """Copy the latest local sweep script to the remote path."""
    local_script = Path(__file__).parent.parent / "scripts" / "per_frame_sweep.py"
    if not local_script.exists():
        logger.warning("per_frame_sweep.py not found locally at %s", local_script)
        return
    remote_dir = str(Path(SWEEP_REMOTE_SCRIPT).parent)
    subprocess.run(
        _ssh_cmd() + [f"mkdir -p {remote_dir}"],
        capture_output=True, timeout=10,
    )
    scp = ["sshpass", "-p", SAM3D_PASSWORD] if SAM3D_PASSWORD else []
    scp += [
        "scp", "-o", "StrictHostKeyChecking=no",
        str(local_script),
        f"{SAM3D_USER}@{SAM3D_HOST}:{SWEEP_REMOTE_SCRIPT}",
    ]
    result = subprocess.run(scp, capture_output=True, text=True, timeout=30)
    if result.returncode == 0:
        logger.info("Deployed sweep script to %s", SWEEP_REMOTE_SCRIPT)
    else:
        logger.warning("Sweep script deploy failed: %s", result.stderr[:200])


def _build_input_video_from_frames(frames_dir: Path, dest: Path, fps: float) -> None:
    """Assemble contiguous %05d.jpg frames in `frames_dir` (starting at 00000)
    into an mp4 with ffmpeg. Uses the default codec so this works regardless of
    whether libx264 was compiled into the local ffmpeg build."""
    result = subprocess.run(
        [
            "ffmpeg", "-y",
            "-framerate", f"{fps:.3f}",
            "-start_number", "0",
            "-i", str(frames_dir / "%05d.jpg"),
            "-pix_fmt", "yuv420p",
            str(dest),
        ],
        capture_output=True, timeout=120,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed (exit {result.returncode}): {result.stderr.decode()[-500:]}")


def generate_stages_for_run(
    run_id: str,
    on_progress: Optional[ProgressCallback] = None,
    frame_stride: int = 1,
    max_frames: int = 0,
) -> dict:
    """Run the full pipeline-stage sweep for an inference run.

    Returns a dict with aggregate stats. Side effects:
      - uploads stage artifacts to Supabase storage bucket `stages` at
        `<run_id>/<frame_seq:04d>/<file>`
      - inserts one `stage_frames` row per frame processed
      - sets `inference_runs.stages_status = 'done' | 'error'`
    """
    if on_progress is None:
        on_progress = _noop_progress

    sb = get_supabase()
    run = sb.table("inference_runs").select("*").eq("id", run_id).single().execute()
    if not run.data:
        raise ValueError(f"run {run_id} not found")
    clip_id = run.data["clip_id"]
    clip = sb.table("clips").select("*").eq("clip_id", clip_id).single().execute()
    fps = float(clip.data.get("recording_fps") or 30)

    # Pull the run's extracted frames (via the most recent extraction)
    extractions = (
        sb.table("frame_extractions")
        .select("id, created_at")
        .eq("clip_id", clip_id)
        .order("created_at", desc=True)
        .limit(1)
        .execute()
    )
    if not extractions.data:
        raise ValueError(f"no extractions for clip {clip_id}")
    extraction_id = extractions.data[0]["id"]
    frames = (
        sb.table("extracted_frames")
        .select("seq, storage_path")
        .eq("extraction_id", extraction_id)
        .order("seq")
        .execute()
    ).data
    if not frames:
        raise ValueError(f"no extracted_frames for extraction {extraction_id}")

    sb.table("inference_runs").update({"stages_status": "running"}).eq("id", run_id).execute()
    on_progress(0, len(frames), f"starting sweep on {len(frames)} frames")

    try:
        return _run_sweep_pipeline(
            sb=sb, run_id=run_id, fps=fps, frames=frames,
            on_progress=on_progress,
            frame_stride=frame_stride, max_frames=max_frames,
        )
    except Exception:
        sb.table("inference_runs").update({"stages_status": "error"}).eq("id", run_id).execute()
        raise


def _run_sweep_pipeline(
    *,
    sb,
    run_id: str,
    fps: float,
    frames: list,
    on_progress: ProgressCallback,
    frame_stride: int,
    max_frames: int,
) -> dict:

    # Download frames to a local tempdir. We rename to a contiguous %05d sequence
    # so ffmpeg's image2 input can glob them cleanly, while remembering the
    # original Supabase frame_seq for later upload paths.
    local_dir = Path(tempfile.mkdtemp(prefix="athlense-stages-"))
    frames_dir = local_dir / "frames_src"
    frames_dir.mkdir()
    contiguous_to_seq: dict[int, int] = {}
    for i, fr in enumerate(frames):
        data = download_from_storage("frames", fr["storage_path"])
        (frames_dir / f"{i:05d}.jpg").write_bytes(data)
        contiguous_to_seq[i] = fr["seq"]

    # Assemble a lightweight .mp4 so per_frame_sweep.py can scan with OpenCV
    video_path = local_dir / "clip.mp4"
    _build_input_video_from_frames(frames_dir, video_path, fps)
    on_progress(0, len(frames), "video assembled, uploading to GPU")

    # Ship video to remote, run sweep, pull output
    job_id = uuid.uuid4().hex[:12]
    remote_job = f"{SAM3D_WORK_DIR}/stages-{job_id}"
    deploy_sweep_script()
    subprocess.run(_ssh_cmd() + [f"mkdir -p {remote_job}"], capture_output=True, timeout=10)
    scp_up = ["sshpass", "-p", SAM3D_PASSWORD] if SAM3D_PASSWORD else []
    scp_up += [
        "scp", "-o", "StrictHostKeyChecking=no",
        str(video_path),
        f"{SAM3D_USER}@{SAM3D_HOST}:{remote_job}/clip.mp4",
    ]
    subprocess.run(scp_up, check=True, capture_output=True, timeout=120)

    on_progress(0, len(frames), "running sweep on GPU")
    sweep_cmd = (
        f"{SAM3D_CONDA_PATH} run --no-capture-output -n {SAM3D_CONDA_ENV} "
        f"python {SWEEP_REMOTE_SCRIPT} "
        f"--video {remote_job}/clip.mp4 "
        f"--out-dir {remote_job}/out "
        f"--frame-stride {frame_stride} "
        + (f"--max-frames {max_frames} " if max_frames > 0 else "")
    )
    proc = subprocess.Popen(
        _ssh_cmd() + [sweep_cmd],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    processed = 0
    while True:
        line = proc.stdout.readline()
        if not line and proc.poll() is not None:
            break
        if not line:
            continue
        if line.startswith("[frame"):
            processed += 1
            on_progress(processed, len(frames) // frame_stride, line.strip())
    if proc.returncode != 0:
        err = proc.stderr.read()
        sb.table("inference_runs").update({"stages_status": "error"}).eq("id", run_id).execute()
        raise RuntimeError(f"sweep failed: {err[:500]}")

    # Pull the out/ dir to local
    local_out = local_dir / "out"
    local_out.mkdir(exist_ok=True)
    rsync_dl = ["sshpass", "-p", SAM3D_PASSWORD] if SAM3D_PASSWORD else []
    rsync_dl += [
        "scp", "-r", "-o", "StrictHostKeyChecking=no",
        f"{SAM3D_USER}@{SAM3D_HOST}:{remote_job}/out/.",
        str(local_out),
    ]
    subprocess.run(rsync_dl, check=True, capture_output=True, timeout=300)

    # Load aggregate summary
    agg = json.loads((local_out / "summary.json").read_text())

    # Upload each frame's artifacts and insert DB rows.
    # `frame_index` in the sweep output refers to the contiguous video frame
    # number; map it back to the original Supabase `extracted_frames.seq` so
    # the stage rows line up with other per-frame data.
    rows = []
    for fsum in agg["frames"]:
        contiguous_idx = fsum["frame_index"]
        seq = contiguous_to_seq.get(contiguous_idx, contiguous_idx)
        fdir = local_out / "frames" / f"{contiguous_idx:04d}"
        prefix = f"{run_id}/{seq:04d}"
        uploaded: dict[str, str] = {}

        def _upload(name: str, content_type: str) -> Optional[str]:
            p = fdir / name
            if not p.exists():
                return None
            dest = f"{prefix}/{name}"
            upload_to_storage(STAGES_BUCKET, dest, p.read_bytes(), content_type)
            return dest

        uploaded["input_path"] = _upload("input.jpg", "image/jpeg")
        uploaded["yolo_overlay_path"] = _upload("yolo_bboxes.jpg", "image/jpeg")
        uploaded["mask_overlay_path"] = _upload("mask_overlay.jpg", "image/jpeg")
        uploaded["mesh_nomask_path"] = _upload("no_mask_mesh.jpg", "image/jpeg")
        uploaded["mesh_withmask_path"] = _upload("with_mask_mesh.jpg", "image/jpeg")
        uploaded["side_by_side_path"] = _upload("side_by_side.jpg", "image/jpeg")

        mask_paths: list[str] = []
        for i in range(fsum.get("sam2_mask_count", 0)):
            dest = _upload(f"mask_{i}.png", "image/png")
            if dest:
                mask_paths.append(dest)

        rows.append({
            "inference_run_id": run_id,
            "frame_seq": seq,
            "yolo_boxes_raw": fsum.get("yolo_boxes_raw"),
            "yolo_boxes_kept": fsum.get("yolo_boxes_kept"),
            "sam2_scores": fsum.get("sam2_scores"),
            "sam2_mask_count": fsum.get("sam2_mask_count", 0),
            "no_mask_persons": fsum.get("no_mask_persons"),
            "no_mask_latency_ms": fsum.get("no_mask_latency_ms"),
            "with_mask_persons": fsum.get("with_mask_persons"),
            "with_mask_latency_ms": fsum.get("with_mask_latency_ms"),
            "mask_paths": mask_paths,
            **uploaded,
        })

    if rows:
        for chunk_start in range(0, len(rows), 50):
            sb.table("stage_frames").upsert(
                rows[chunk_start:chunk_start + 50],
                on_conflict="inference_run_id,frame_seq",
            ).execute()

    # Remote cleanup of our own job dir (not of any shared data)
    try:
        subprocess.run(
            _ssh_cmd() + [f"rm -rf {remote_job}"],
            capture_output=True, timeout=20,
        )
    except Exception:  # noqa: BLE001
        pass

    sb.table("inference_runs").update({"stages_status": "done"}).eq("id", run_id).execute()
    on_progress(len(rows), len(frames) // frame_stride, "done")

    return {
        "run_id": run_id,
        "frames_processed": len(rows),
        "stride": frame_stride,
    }
