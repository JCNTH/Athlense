"""Person-to-person interaction detection from 3D joint positions.

Analyzes spatial relationships between tracked persons to detect:
- Proximity events (closing distance, contact, separation)
- Interaction phases (approaching → contact → separating)
- Concurrent biomechanical risk (proximity + risky kinematics)

Key insight from literature: 42% of soccer ACL injuries are "indirect contact"
— the opponent's presence triggers risky kinematics without direct body contact.
Detecting proximity + risk co-occurrence is more important than precise collision.
"""
import logging
from itertools import combinations
import numpy as np
from scipy.spatial.distance import cdist

logger = logging.getLogger(__name__)

# SMPL-X joint indices for COM approximation (pelvis + hips)
JOINT_PELVIS = 0
JOINT_LEFT_HIP = 1
JOINT_RIGHT_HIP = 2

# Thresholds (meters, m/s, degrees)
PROXIMITY_CLOSE = 0.5      # meters — "close proximity"
PROXIMITY_CONTACT = 0.2    # meters — "likely contact"
CLOSING_SPEED_FAST = 0.5   # m/s — "fast approach"
DECEL_THRESHOLD = 3.0      # m/s^2 — "significant deceleration"
COD_THRESHOLD = 30.0       # degrees — "significant direction change"


def _compute_com(joint_positions: list | np.ndarray) -> np.ndarray:
    """Compute center of mass from pelvis + hip joints."""
    joints = np.array(joint_positions)
    if joints.ndim != 2 or joints.shape[0] < 3:
        return np.zeros(3)
    return np.mean(joints[[JOINT_PELVIS, JOINT_LEFT_HIP, JOINT_RIGHT_HIP]], axis=0)


def detect_interactions(
    person_joints: dict[int, list[dict]],
    fps: float = 24.0,
) -> list[dict]:
    """
    Detect interaction events between all pairs of tracked persons.

    Args:
        person_joints: dict mapping person_id -> list of {frame_seq, joint_positions, timestamp_s}
            sorted by frame_seq. Joint positions are (N, 3) arrays.
        fps: video frame rate for velocity computation.

    Returns:
        list of interaction event dicts with fields:
            person_a_id, person_b_id, frame_seq, min_distance, closing_speed,
            phase, person_a_decel, person_b_decel, person_a_cod_angle, person_b_cod_angle
    """
    person_ids = sorted(person_joints.keys())
    if len(person_ids) < 2:
        return []

    # Pre-compute per-person COM trajectories, velocities, accelerations
    # CRITICAL: joint_positions are in per-person camera space (root at origin).
    # Offset by cam_t to get world-space positions for inter-person distance.
    person_data = {}
    for pid in person_ids:
        frames_data = person_joints[pid]
        if not frames_data:
            continue

        # Filter out frames with missing joint data
        frames_data = [f for f in frames_data if f.get("joint_positions")]
        if not frames_data:
            continue

        frame_seqs = [f["frame_seq"] for f in frames_data]
        # Offset joints by cam_t to get world-space coordinates
        cam_ts = [np.array(f.get("cam_t", [0, 0, 0])) for f in frames_data]
        coms = np.array([_compute_com(f["joint_positions"]) + ct for f, ct in zip(frames_data, cam_ts)])

        # Velocity (m/s) via finite difference
        if len(coms) >= 2:
            velocities = np.diff(coms, axis=0) * fps
        else:
            velocities = np.zeros((max(len(coms) - 1, 1), 3))

        # Speed (scalar)
        speeds = np.linalg.norm(velocities, axis=1)

        # Acceleration (m/s^2)
        if len(velocities) >= 2:
            accelerations = np.diff(velocities, axis=0) * fps
        else:
            accelerations = np.zeros((max(len(velocities) - 1, 1), 3))

        # Deceleration magnitude (negative speed derivative)
        decel = np.zeros(len(coms))
        if len(speeds) >= 2:
            speed_diff = np.diff(speeds) * fps
            for i, sd in enumerate(speed_diff):
                decel[i + 1] = max(0, -sd)  # positive = decelerating

        # Change-of-direction angle (degrees between consecutive velocity vectors)
        cod_angles = np.zeros(len(coms))
        if len(velocities) >= 2:
            for i in range(len(velocities) - 1):
                v1 = velocities[i]
                v2 = velocities[i + 1]
                n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
                if n1 > 0.01 and n2 > 0.01:
                    cos_angle = np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1)
                    cod_angles[i + 1] = np.degrees(np.arccos(cos_angle))

        # All joint positions in WORLD space for pairwise distance computation
        all_joints = [np.array(f["joint_positions"]) + ct for f, ct in zip(frames_data, cam_ts)]

        person_data[pid] = {
            "frame_seqs": frame_seqs,
            "coms": coms,
            "velocities": velocities,
            "decel": decel,
            "cod_angles": cod_angles,
            "all_joints": all_joints,
            "frame_idx_map": {seq: i for i, seq in enumerate(frame_seqs)},
        }

    # Compute pairwise interactions
    events = []
    for pid_a, pid_b in combinations(person_ids, 2):
        if pid_a not in person_data or pid_b not in person_data:
            continue

        da = person_data[pid_a]
        db = person_data[pid_b]

        # Find overlapping frames
        common_frames = sorted(set(da["frame_seqs"]) & set(db["frame_seqs"]))
        if not common_frames:
            continue

        prev_dist = None
        for frame_seq in common_frames:
            idx_a = da["frame_idx_map"][frame_seq]
            idx_b = db["frame_idx_map"][frame_seq]

            # Min joint-to-joint distance
            joints_a = da["all_joints"][idx_a]
            joints_b = db["all_joints"][idx_b]
            if joints_a.ndim == 2 and joints_b.ndim == 2 and len(joints_a) > 0 and len(joints_b) > 0:
                min_dist = float(cdist(joints_a, joints_b).min())
            else:
                min_dist = float("inf")

            # COM distance and closing speed
            com_dist = float(np.linalg.norm(da["coms"][idx_a] - db["coms"][idx_b]))
            if prev_dist is not None:
                closing_speed = (prev_dist - com_dist) * fps
            else:
                closing_speed = 0.0
            prev_dist = com_dist

            # Phase classification
            if min_dist > 1.0:
                phase = "neutral"
            elif min_dist > PROXIMITY_CLOSE and closing_speed > CLOSING_SPEED_FAST:
                phase = "approaching"
            elif min_dist <= PROXIMITY_CONTACT:
                phase = "contact"
            elif min_dist <= PROXIMITY_CLOSE and closing_speed < -CLOSING_SPEED_FAST:
                phase = "separating"
            elif min_dist <= PROXIMITY_CLOSE:
                phase = "close"
            else:
                phase = "neutral"

            events.append({
                "person_a_id": pid_a,
                "person_b_id": pid_b,
                "frame_seq": frame_seq,
                "min_distance": round(min_dist, 4),
                "closing_speed": round(closing_speed, 3),
                "phase": phase,
                "person_a_decel": round(float(da["decel"][idx_a]), 3),
                "person_b_decel": round(float(db["decel"][idx_b]), 3),
                "person_a_cod_angle": round(float(da["cod_angles"][idx_a]), 2),
                "person_b_cod_angle": round(float(db["cod_angles"][idx_b]), 2),
            })

    # Sort by frame_seq, then by min_distance (closest pairs first)
    events.sort(key=lambda e: (e["frame_seq"], e["min_distance"]))

    logger.info(f"Detected {len(events)} interaction events across "
                f"{len(list(combinations(person_ids, 2)))} person pairs")

    return events
