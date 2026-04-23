"""Remote SAM3D inference via SSH to GPU lab machine.

Transfers extracted frames via tar pipe, runs infer_and_render.py,
parses progress from stdout, and retrieves results.json + overlay.mp4.
"""

import asyncio
import json
import logging
import os
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)

SAM3D_HOST = os.environ.get("SAM3D_HOST", "172.24.56.10")
SAM3D_USER = os.environ.get("SAM3D_USER", "cmumbl")
SAM3D_PASSWORD = os.environ.get("SAM3D_PASSWORD", "cmumbl")
SAM3D_CONDA_ENV = os.environ.get("SAM3D_CONDA_ENV", "sam_3d_body")
SAM3D_CONDA_PATH = os.environ.get("SAM3D_CONDA_PATH", "/home/cmumbl/Software/anaconda3/bin/conda")
SAM3D_WORK_DIR = os.environ.get("SAM3D_WORK_DIR", "/tmp/athlense-jobs")
SAM3D_REMOTE_SCRIPT = os.environ.get(
    "SAM3D_REMOTE_SCRIPT",
    "/home/cmumbl/Code/athlense-scripts/infer_and_render.py",
)

_TRANSFER_TIMEOUT = 60
_PER_FRAME_TIMEOUT = 120
_TOTAL_JOB_TIMEOUT = 1800

_gpu_lock = asyncio.Lock()

ProgressCallback = Callable[[str, int, int, str], None]


def _ssh_cmd() -> list[str]:
    """Build base SSH command with sshpass password auth."""
    ssh_args = [
        "ssh", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=10",
        f"{SAM3D_USER}@{SAM3D_HOST}",
    ]
    if SAM3D_PASSWORD:
        return ["sshpass", "-p", SAM3D_PASSWORD] + ssh_args
    return ssh_args


def deploy_script() -> None:
    """Deploy infer_and_render.py to the remote machine if not present."""
    local_script = Path(__file__).parent.parent / "scripts" / "infer_and_render.py"
    if not local_script.exists():
        logger.warning("Local script not found: %s", local_script)
        return

    remote_dir = str(Path(SAM3D_REMOTE_SCRIPT).parent)
    ssh_base = _ssh_cmd()

    subprocess.run(
        ssh_base + [f"mkdir -p {remote_dir}"],
        capture_output=True, timeout=10,
    )

    scp_cmd = ["sshpass", "-p", SAM3D_PASSWORD] if SAM3D_PASSWORD else []
    scp_cmd += [
        "scp", "-o", "StrictHostKeyChecking=no",
        str(local_script),
        f"{SAM3D_USER}@{SAM3D_HOST}:{SAM3D_REMOTE_SCRIPT}",
    ]
    result = subprocess.run(scp_cmd, capture_output=True, text=True, timeout=30)
    if result.returncode == 0:
        logger.info("Deployed script to %s:%s", SAM3D_HOST, SAM3D_REMOTE_SCRIPT)
    else:
        logger.warning("Script deploy failed: %s", result.stderr[:200])


def run_ssh_inference(
    local_frame_dir: str,
    bboxes: Optional[list] = None,
    fps: float = 30.0,
    on_progress: Optional[ProgressCallback] = None,
    cancel_event: Optional["asyncio.Event"] = None,
    anchor_frame_seq: Optional[int] = None,
    use_sam2_video: bool = False,
    ablation: bool = False,
) -> tuple[dict, Optional[bytes]]:
    """Run SAM3D inference on remote GPU via SSH.

    Args:
        local_frame_dir: Directory containing frame_XXXXX_T.TTT.jpg files.
        bboxes: Bounding boxes [[x1,y1,x2,y2],...].
            - Legacy path (`use_sam2_video=False`): applied to EVERY frame, no masks.
            - Merged path (`use_sam2_video=True`): treated as anchor bboxes; SAM 2
              video predictor propagates them, SAM 3D runs mask-conditioned.
        fps: Video FPS for overlay video assembly.
        on_progress: Callback(step, current, total, detail).
        cancel_event: If set, kills the SSH process.
        anchor_frame_seq: Sequence index (in extracted frames dir) where the user
            paused and picked bboxes. Only used if use_sam2_video is True.
        use_sam2_video: If True, invoke merged SAM 2 video + mask-conditioned SAM 3D path.
        ablation: If True (only with use_sam2_video), also run SAM 3D without masks.

    Returns:
        (results_dict, overlay_mp4_bytes_or_None, frames_tar_bytes_or_None)
        The frames tar (uncompressed) contains `frames/<NNNNN>/{input,yolo_bboxes,
        mask_overlay,mesh_overlay,side_by_side}.jpg + mask_*.png` — only populated
        when `use_sam2_video=True` (the merged pipeline writes it). None otherwise.
    """
    if not SAM3D_HOST:
        raise ValueError("SAM3D_HOST not configured")

    if on_progress is None:
        on_progress = lambda *a: None

    job_id = uuid.uuid4().hex[:12]
    remote_dir = f"{SAM3D_WORK_DIR}/{job_id}"

    # Write bboxes.json and (if merged path) anchor_bboxes.json into the frame
    # dir so they get tar'd over alongside the frames.
    if bboxes:
        if use_sam2_video:
            anchor_path = os.path.join(local_frame_dir, "anchor_bboxes.json")
            with open(anchor_path, "w") as f:
                json.dump(bboxes, f)
        else:
            bboxes_path = os.path.join(local_frame_dir, "bboxes.json")
            with open(bboxes_path, "w") as f:
                json.dump(bboxes, f)

    frame_count = len(list(Path(local_frame_dir).glob("*.jpg")))
    t0 = time.monotonic()

    ssh_base = _ssh_cmd()

    on_progress("uploading", 0, frame_count, f"Transferring {frame_count} frames to GPU")

    tar_proc = subprocess.Popen(
        ["tar", "cf", "-", "-C", local_frame_dir, "."],
        stdout=subprocess.PIPE,
    )
    ssh_upload = subprocess.Popen(
        ssh_base + [f"mkdir -p {remote_dir} && tar xf - -C {remote_dir}"],
        stdin=tar_proc.stdout,
    )
    tar_proc.stdout.close()
    ssh_upload.communicate(timeout=_TRANSFER_TIMEOUT)

    tar_rc = tar_proc.wait()
    if tar_rc != 0:
        raise RuntimeError(f"tar archiving failed (exit {tar_rc})")
    if ssh_upload.returncode != 0:
        raise RuntimeError(f"Frame upload failed (ssh exit {ssh_upload.returncode})")

    on_progress("uploading", frame_count, frame_count, f"Transferred {frame_count} frames")

    on_progress("inferring", 0, frame_count, f"Running SAM 3D-Body inference + rendering")

    if use_sam2_video and bboxes:
        anchor_seq = anchor_frame_seq if anchor_frame_seq is not None else 0
        extra_args = (
            f"--anchor-bboxes-file {remote_dir}/anchor_bboxes.json "
            f"--anchor-frame-seq {anchor_seq} "
            f"--use-sam2-video "
            + ("--ablation " if ablation else "")
        )
    elif bboxes:
        extra_args = f"--bboxes-file {remote_dir}/bboxes.json "
    else:
        extra_args = ""

    inference_cmd = (
        f"{SAM3D_CONDA_PATH} run --no-capture-output -n {SAM3D_CONDA_ENV} "
        f"python {SAM3D_REMOTE_SCRIPT} "
        f"--input-dir {remote_dir} "
        f"--output {remote_dir}/results.json "
        f"--overlay-dir {remote_dir}/overlay "
        f"--instrument-file {remote_dir}/instrument.jsonl "
        f"--fps {fps} "
        f"{extra_args}"
    )

    proc = subprocess.Popen(
        ssh_base + [inference_cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    job_timeout = min(_PER_FRAME_TIMEOUT * frame_count, _TOTAL_JOB_TIMEOUT)
    deadline = time.monotonic() + job_timeout

    while proc.poll() is None:
        if cancel_event and cancel_event.is_set():
            proc.kill()
            try:
                subprocess.run(
                    ssh_base + [f"pkill -f 'infer_and_render.py.*{remote_dir}'"],
                    capture_output=True, timeout=5,
                )
            except Exception:
                pass
            raise RuntimeError("Inference cancelled")

        if time.monotonic() > deadline:
            proc.kill()
            raise RuntimeError(f"Inference timed out after {job_timeout}s")

        line = proc.stdout.readline().strip()
        if not line:
            continue
        if line.startswith("PROGRESS:"):
            # Two formats:
            #   PROGRESS:n/total:detail                   (legacy single-phase)
            #   PROGRESS:sam2:n/total:detail              (sam2 tracking phase)
            #   PROGRESS:sam3d:n/total:detail             (sam3d inference phase)
            body = line[9:]
            head, _, rest = body.partition(":")
            step = "inferring"
            if head in ("sam2", "sam3d"):
                step = "sam2_tracking" if head == "sam2" else "sam3d_inferring"
                frac_str, _, detail = rest.partition(":")
            else:
                frac_str, detail = head, rest

            try:
                frac = frac_str.split("/")
                cur = int(frac[0])
                tot = int(frac[1]) if len(frac) > 1 else frame_count
                on_progress(step, cur, tot, detail)
            except (ValueError, IndexError):
                pass

    if proc.returncode != 0:
        stderr = proc.stderr.read()
        raise RuntimeError(f"Inference failed (exit {proc.returncode}): {stderr[:500]}")

    on_progress("downloading", 0, 1, "Retrieving results")

    result = subprocess.run(
        ssh_base + [f"cat {remote_dir}/results.json"],
        capture_output=True, text=True, timeout=60,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Failed to retrieve results: {result.stderr[:300]}")

    results_dict = json.loads(result.stdout)

    # Best-effort: pull the per-frame instrumentation log if the remote wrote
    # one. Missing file is fine (older infer_and_render.py deployments).
    try:
        instr = subprocess.run(
            ssh_base + [f"cat {remote_dir}/instrument.jsonl 2>/dev/null || true"],
            capture_output=True, text=True, timeout=20,
        )
        if instr.returncode == 0 and instr.stdout.strip():
            lines = [
                json.loads(ln) for ln in instr.stdout.splitlines() if ln.strip()
            ]
            results_dict["instrumentation"] = lines
    except Exception as e:
        logger.warning("Instrumentation fetch failed: %s", e)

    on_progress("downloading", 1, 3, "Results retrieved, downloading overlay video...")

    overlay_bytes = None
    try:
        dl = subprocess.run(
            ssh_base + [f"cat {remote_dir}/overlay.mp4"],
            capture_output=True, timeout=120,
        )
        if dl.returncode == 0 and len(dl.stdout) > 1000:
            overlay_bytes = dl.stdout
            on_progress("downloading", 2, 3, f"Overlay video downloaded ({len(dl.stdout) // 1024}KB)")
        else:
            logger.warning("Overlay video download failed or too small")
    except Exception as e:
        logger.warning("Overlay video download failed: %s", e)

    # Pull per-frame artifacts as one uncompressed tar. Only the merged
    # pipeline populates this tree; legacy path leaves it empty and the
    # tar will be a tiny header — we guard on byte count.
    frames_tar_bytes = None
    if use_sam2_video:
        try:
            on_progress("downloading", 2, 3, "Retrieving per-frame artifacts...")
            tar_dl = subprocess.run(
                ssh_base + [
                    f"cd {remote_dir} && [ -d frames ] && tar cf - frames 2>/dev/null || true"
                ],
                capture_output=True, timeout=180,
            )
            if tar_dl.returncode == 0 and len(tar_dl.stdout) > 1024:
                frames_tar_bytes = tar_dl.stdout
                mb = len(tar_dl.stdout) / (1024 * 1024)
                on_progress("downloading", 3, 3,
                            f"Per-frame artifacts downloaded ({mb:.1f} MB)")
            else:
                logger.info("No per-frame artifacts to download (tar empty)")
        except Exception as e:
            logger.warning("Frames tar download failed: %s", e)

    try:
        subprocess.run(
            ssh_base + [f"rm -rf {remote_dir}"],
            capture_output=True, timeout=15,
        )
    except Exception:
        pass

    elapsed = time.monotonic() - t0
    logger.info("SSH SAM3D job completed in %.1fs", elapsed)
    on_progress("downloading", 3, 3, f"Done in {elapsed:.0f}s")

    return results_dict, overlay_bytes, frames_tar_bytes
