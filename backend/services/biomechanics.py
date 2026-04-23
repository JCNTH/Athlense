"""Joint angle computation from SMPL-X 3D joint positions.

Computes clinically relevant angles for ACL injury risk assessment:
- Knee valgus (frontal plane)
- Knee flexion (sagittal plane)
- Hip abduction / flexion
- Ankle dorsiflexion
- Trunk lateral / forward flexion
"""
import numpy as np
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ── Joint index layouts ────────────────────────────────────
# SMPL-X body joint mapping (the historical default)
SMPLX_JOINT_INDICES: dict[str, int] = {
    "pelvis": 0,
    "left_hip": 1,
    "right_hip": 2,
    "spine": 3,
    "left_knee": 4,
    "right_knee": 5,
    "left_ankle": 7,
    "right_ankle": 8,
    "neck": 12,
    "left_shoulder": 16,
    "right_shoulder": 17,
}

# MHR70 keypoint mapping — what SAM 3D Body's pred_keypoints_3d returns
# (matches indices used in main.py _compute_basic_biomechanics)
MHR70_JOINT_INDICES: dict[str, int] = {
    "pelvis": 0,
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_hip": 9,
    "right_hip": 10,
    "left_knee": 11,
    "right_knee": 12,
    "left_ankle": 13,
    "right_ankle": 14,
    # MHR70 has no explicit spine/neck joints matching SMPL-X semantics;
    # fall back to interpolated values below.
    "spine": -1,   # sentinel — we synthesize this from pelvis + shoulders
    "neck": -1,    # sentinel — we synthesize this from shoulders
}

JOINT_INDEX_LAYOUTS: dict[str, dict[str, int]] = {
    "smplx": SMPLX_JOINT_INDICES,
    "mhr70": MHR70_JOINT_INDICES,
}

# Legacy module-level constants kept for backward compatibility with any
# external caller. These remain SMPL-X; the new code path routes via
# `_resolve_indices()` when given a `joint_format` arg.
JOINT_PELVIS = SMPLX_JOINT_INDICES["pelvis"]
JOINT_LEFT_HIP = SMPLX_JOINT_INDICES["left_hip"]
JOINT_RIGHT_HIP = SMPLX_JOINT_INDICES["right_hip"]
JOINT_SPINE = SMPLX_JOINT_INDICES["spine"]
JOINT_LEFT_KNEE = SMPLX_JOINT_INDICES["left_knee"]
JOINT_RIGHT_KNEE = SMPLX_JOINT_INDICES["right_knee"]
JOINT_LEFT_ANKLE = SMPLX_JOINT_INDICES["left_ankle"]
JOINT_RIGHT_ANKLE = SMPLX_JOINT_INDICES["right_ankle"]
JOINT_NECK = SMPLX_JOINT_INDICES["neck"]
JOINT_LEFT_SHOULDER = SMPLX_JOINT_INDICES["left_shoulder"]
JOINT_RIGHT_SHOULDER = SMPLX_JOINT_INDICES["right_shoulder"]


def _resolve_indices(joint_format: str) -> dict[str, int]:
    """Look up the joint-index layout for the requested format."""
    key = joint_format.lower()
    if key not in JOINT_INDEX_LAYOUTS:
        raise ValueError(
            f"Unknown joint_format {joint_format!r}; "
            f"expected one of {sorted(JOINT_INDEX_LAYOUTS)}"
        )
    return JOINT_INDEX_LAYOUTS[key]


def _get_joint(
    joints: np.ndarray, idx: int, fallback: Optional[np.ndarray] = None
) -> np.ndarray:
    """Safely read a joint by index, with a fallback for sentinel (-1) values."""
    if idx < 0 or idx >= joints.shape[0]:
        if fallback is not None:
            return fallback
        return np.zeros(3, dtype=joints.dtype)
    return joints[idx]

# Anatomical plane axes (assuming SMPL-X coordinate frame):
# X = right (+), Y = up (+), Z = forward (+)
AXIS_RIGHT = np.array([1.0, 0.0, 0.0])
AXIS_UP = np.array([0.0, 1.0, 0.0])
AXIS_FORWARD = np.array([0.0, 0.0, 1.0])


def _angle_between_vectors(v1: np.ndarray, v2: np.ndarray) -> float:
    """
    Compute angle in degrees between two 3D vectors.

    Uses atan2(cross, dot) for numerical stability near 0 and 180 degrees.
    """
    v1_norm = np.linalg.norm(v1)
    v2_norm = np.linalg.norm(v2)
    if v1_norm < 1e-8 or v2_norm < 1e-8:
        return 0.0

    v1_u = v1 / v1_norm
    v2_u = v2 / v2_norm

    dot = np.clip(np.dot(v1_u, v2_u), -1.0, 1.0)
    cross_mag = np.linalg.norm(np.cross(v1_u, v2_u))

    angle_rad = np.arctan2(cross_mag, dot)
    return float(np.degrees(angle_rad))


def _project_onto_plane(v: np.ndarray, plane_normal: np.ndarray) -> np.ndarray:
    """Project vector v onto a plane defined by its normal."""
    n = plane_normal / np.linalg.norm(plane_normal)
    return v - np.dot(v, n) * n


def _signed_angle_about_axis(v1: np.ndarray, v2: np.ndarray, axis: np.ndarray) -> float:
    """
    Compute signed angle between v1 and v2 about a given axis.
    Positive = v1 rotates toward v2 in the right-hand rule direction.
    """
    v1_p = _project_onto_plane(v1, axis)
    v2_p = _project_onto_plane(v2, axis)

    n1 = np.linalg.norm(v1_p)
    n2 = np.linalg.norm(v2_p)
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0

    v1_p /= n1
    v2_p /= n2

    dot = np.clip(np.dot(v1_p, v2_p), -1.0, 1.0)
    cross = np.cross(v1_p, v2_p)
    sign = 1.0 if np.dot(cross, axis) >= 0 else -1.0

    return float(sign * np.degrees(np.arccos(dot)))


def compute_joint_angles(
    joint_positions: list | np.ndarray,
    joint_format: str = "smplx",
) -> dict:
    """
    Compute clinically relevant joint angles from 3D joint positions.

    Args:
        joint_positions: array-like of shape (N, 3), containing joint positions
            in 3D world coordinates.
        joint_format: "smplx" (N>=18) or "mhr70" (N>=15). The remote SAM 3D Body
            pipeline returns MHR70 keypoints; legacy callers default to SMPL-X.

    Returns:
        dict with angle values in degrees:
            - knee_valgus_l / knee_valgus_r
            - knee_flexion_l / knee_flexion_r
            - hip_abduction_l / hip_abduction_r
            - hip_flexion_l / hip_flexion_r
            - ankle_dorsiflexion_l / ankle_dorsiflexion_r
            - trunk_lateral_flexion
            - trunk_forward_flexion
    """
    joints = np.array(joint_positions, dtype=np.float64)
    indices = _resolve_indices(joint_format)

    min_required = max(i for i in indices.values() if i >= 0) + 1
    if joints.ndim != 2 or joints.shape[0] < min_required or joints.shape[1] != 3:
        logger.warning(
            f"Joint array shape {joints.shape} — expected (>={min_required}, 3) "
            f"for joint_format={joint_format!r}. Returning zeros."
        )
        return _zero_angles()

    # Extract key joint positions — MHR70 lacks explicit spine/neck, so we
    # synthesize them from pelvis + shoulders when the layout says so.
    pelvis = _get_joint(joints, indices["pelvis"])
    l_hip = _get_joint(joints, indices["left_hip"])
    r_hip = _get_joint(joints, indices["right_hip"])
    l_knee = _get_joint(joints, indices["left_knee"])
    r_knee = _get_joint(joints, indices["right_knee"])
    l_ankle = _get_joint(joints, indices["left_ankle"])
    r_ankle = _get_joint(joints, indices["right_ankle"])
    l_shoulder = _get_joint(joints, indices["left_shoulder"])
    r_shoulder = _get_joint(joints, indices["right_shoulder"])

    shoulder_mid = (l_shoulder + r_shoulder) / 2.0
    spine = _get_joint(joints, indices["spine"], fallback=(pelvis + shoulder_mid) / 2.0)
    neck = _get_joint(joints, indices["neck"], fallback=shoulder_mid)

    # ── Compute body-relative axes ─────────────────────────
    # Medio-lateral axis (right direction) based on hip positions
    hip_midpoint = (l_hip + r_hip) / 2.0
    body_right = r_hip - l_hip
    body_right_norm = np.linalg.norm(body_right)
    if body_right_norm > 1e-8:
        body_right = body_right / body_right_norm
    else:
        body_right = AXIS_RIGHT.copy()

    # Up axis from pelvis to spine
    body_up = spine - pelvis
    body_up_norm = np.linalg.norm(body_up)
    if body_up_norm > 1e-8:
        body_up = body_up / body_up_norm
    else:
        body_up = AXIS_UP.copy()

    # Forward axis as cross product (right x up)
    body_forward = np.cross(body_right, body_up)
    fwd_norm = np.linalg.norm(body_forward)
    if fwd_norm > 1e-8:
        body_forward = body_forward / fwd_norm
    else:
        body_forward = AXIS_FORWARD.copy()

    # ── Knee Flexion ───────────────────────────────────────
    # Angle between thigh and shin vectors (supplement of the included angle)
    # Full extension = ~180° (straight), flexion reduces this

    # Left knee flexion
    l_thigh = l_hip - l_knee      # vector from knee to hip
    l_shin = l_ankle - l_knee     # vector from knee to ankle
    knee_flexion_l = 180.0 - _angle_between_vectors(l_thigh, l_shin)

    # Right knee flexion
    r_thigh = r_hip - r_knee
    r_shin = r_ankle - r_knee
    knee_flexion_r = 180.0 - _angle_between_vectors(r_thigh, r_shin)

    # ── Knee Valgus (Frontal Plane) ────────────────────────
    # Project thigh and shin onto the frontal plane (normal = forward axis)
    # Valgus = knee moves medially relative to hip-ankle line

    # Left knee valgus
    l_thigh_frontal = _project_onto_plane(l_hip - l_knee, body_forward)
    l_shin_frontal = _project_onto_plane(l_ankle - l_knee, body_forward)
    knee_valgus_l_raw = _signed_angle_about_axis(l_thigh_frontal, l_shin_frontal, body_forward)
    # Positive valgus = knee collapses inward (medial deviation)
    knee_valgus_l = abs(knee_valgus_l_raw)

    # Right knee valgus
    r_thigh_frontal = _project_onto_plane(r_hip - r_knee, body_forward)
    r_shin_frontal = _project_onto_plane(r_ankle - r_knee, body_forward)
    knee_valgus_r_raw = _signed_angle_about_axis(r_thigh_frontal, r_shin_frontal, body_forward)
    knee_valgus_r = abs(knee_valgus_r_raw)

    # ── Hip Abduction ──────────────────────────────────────
    # Angle of thigh in the frontal plane relative to vertical (body_up)
    # Abduction = thigh moves laterally away from midline

    l_thigh_vec = l_knee - l_hip
    l_thigh_frontal_full = _project_onto_plane(l_thigh_vec, body_forward)
    hip_abduction_l = abs(_signed_angle_about_axis(
        -body_up, l_thigh_frontal_full, body_forward
    ))

    r_thigh_vec = r_knee - r_hip
    r_thigh_frontal_full = _project_onto_plane(r_thigh_vec, body_forward)
    hip_abduction_r = abs(_signed_angle_about_axis(
        -body_up, r_thigh_frontal_full, body_forward
    ))

    # ── Hip Flexion ────────────────────────────────────────
    # Angle of thigh in the sagittal plane relative to vertical
    # Flexion = thigh moves forward

    l_thigh_sagittal = _project_onto_plane(l_thigh_vec, body_right)
    hip_flexion_l = _signed_angle_about_axis(-body_up, l_thigh_sagittal, body_right)

    r_thigh_sagittal = _project_onto_plane(r_thigh_vec, body_right)
    hip_flexion_r = _signed_angle_about_axis(-body_up, r_thigh_sagittal, body_right)

    # ── Ankle Dorsiflexion ─────────────────────────────────
    # Angle between shin and foot direction (approximated as ankle-to-toe vector)
    # Since we don't have toe joints, use the deviation of the shin from vertical
    # Dorsiflexion = shin tilts forward relative to vertical

    l_shin_vec = l_ankle - l_knee
    l_shin_sagittal = _project_onto_plane(l_shin_vec, body_right)
    ankle_dorsiflexion_l = _signed_angle_about_axis(-body_up, l_shin_sagittal, body_right)

    r_shin_vec = r_ankle - r_knee
    r_shin_sagittal = _project_onto_plane(r_shin_vec, body_right)
    ankle_dorsiflexion_r = _signed_angle_about_axis(-body_up, r_shin_sagittal, body_right)

    # ── Trunk Lateral Flexion ──────────────────────────────
    # Angle of the trunk (pelvis→neck) in the frontal plane relative to vertical
    trunk_vec = neck - pelvis
    trunk_frontal = _project_onto_plane(trunk_vec, body_forward)
    trunk_lateral_flexion = _signed_angle_about_axis(body_up, trunk_frontal, body_forward)

    # ── Trunk Forward Flexion ──────────────────────────────
    # Angle of trunk in sagittal plane relative to vertical
    trunk_sagittal = _project_onto_plane(trunk_vec, body_right)
    trunk_forward_flexion = _signed_angle_about_axis(body_up, trunk_sagittal, body_right)

    return {
        "knee_valgus_l": round(knee_valgus_l, 2),
        "knee_valgus_r": round(knee_valgus_r, 2),
        "knee_flexion_l": round(abs(knee_flexion_l), 2),
        "knee_flexion_r": round(abs(knee_flexion_r), 2),
        "hip_abduction_l": round(hip_abduction_l, 2),
        "hip_abduction_r": round(hip_abduction_r, 2),
        "hip_flexion_l": round(abs(hip_flexion_l), 2),
        "hip_flexion_r": round(abs(hip_flexion_r), 2),
        "ankle_dorsiflexion_l": round(abs(ankle_dorsiflexion_l), 2),
        "ankle_dorsiflexion_r": round(abs(ankle_dorsiflexion_r), 2),
        "trunk_lateral_flexion": round(abs(trunk_lateral_flexion), 2),
        "trunk_forward_flexion": round(abs(trunk_forward_flexion), 2),
    }


def _zero_angles() -> dict:
    """Return a zero-valued angles dict (fallback for bad input)."""
    return {
        "knee_valgus_l": 0.0,
        "knee_valgus_r": 0.0,
        "knee_flexion_l": 0.0,
        "knee_flexion_r": 0.0,
        "hip_abduction_l": 0.0,
        "hip_abduction_r": 0.0,
        "hip_flexion_l": 0.0,
        "hip_flexion_r": 0.0,
        "ankle_dorsiflexion_l": 0.0,
        "ankle_dorsiflexion_r": 0.0,
        "trunk_lateral_flexion": 0.0,
        "trunk_forward_flexion": 0.0,
    }


def compute_biomechanics_timeline(
    joint_positions_per_frame: list[np.ndarray | list],
    timestamps: Optional[list[float]] = None,
    joint_format: str = "smplx",
) -> list[dict]:
    """
    Compute joint angles for a sequence of frames.

    Args:
        joint_positions_per_frame: list of joint position arrays, one per frame
        timestamps: optional list of timestamp values (seconds) per frame
        joint_format: "smplx" or "mhr70" — forwarded to compute_joint_angles.

    Returns:
        list of dicts, one per frame, each containing frame_seq, timestamp_s, and all angles
    """
    timeline = []
    for i, joints in enumerate(joint_positions_per_frame):
        angles = compute_joint_angles(joints, joint_format=joint_format)
        frame_data = {
            "frame_seq": i,
            "timestamp_s": timestamps[i] if timestamps and i < len(timestamps) else 0.0,
            **angles,
        }
        timeline.append(frame_data)
    return timeline
