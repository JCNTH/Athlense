"""ACL risk event detection from biomechanics timeseries.

Scans joint angle timelines for threshold violations that indicate
elevated ACL injury risk during athletic movements.
"""
import copy
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ── Risk Thresholds ────────────────────────────────────────
# Based on biomechanics literature for ACL injury risk factors

THRESHOLDS = {
    "knee_valgus": {
        "value": 12.0,        # degrees — valgus > 12° is concerning
        "direction": "above",
        "metrics": ["knee_valgus_l", "knee_valgus_r"],
        "event_type": "valgus_spike",
        "severity_high": 18.0,  # degrees — very high risk
        "description_template": "{side} knee valgus {value:.1f}° during frame {frame}",
    },
    "knee_flexion_low": {
        "value": 30.0,         # degrees — flexion < 30° at ground contact
        "direction": "below",
        "metrics": ["knee_flexion_l", "knee_flexion_r"],
        "event_type": "stiff_landing",
        "severity_high": 15.0,  # degrees — extremely stiff
        "description_template": "{side} knee flexion only {value:.1f}° (stiff landing) at frame {frame}",
    },
    "trunk_lateral_flexion": {
        "value": 15.0,         # degrees — lateral trunk lean > 15°
        "direction": "above",
        "metrics": ["trunk_lateral_flexion"],
        "event_type": "trunk_lean",
        "severity_high": 25.0,
        "description_template": "Trunk lateral flexion {value:.1f}° at frame {frame}",
    },
    "hip_abduction": {
        "value": 25.0,         # degrees — excessive hip abduction
        "direction": "above",
        "metrics": ["hip_abduction_l", "hip_abduction_r"],
        "event_type": "hip_abduction_excessive",
        "severity_high": 35.0,
        "description_template": "{side} hip abduction {value:.1f}° at frame {frame}",
    },
}


def _side_from_metric(metric_name: str) -> str:
    """Extract L/R side label from metric name."""
    if metric_name.endswith("_l"):
        return "L"
    elif metric_name.endswith("_r"):
        return "R"
    return ""


def _determine_severity(value: float, threshold: float, high_threshold: float, direction: str) -> str:
    """
    Determine severity level based on how far the value exceeds the threshold.

    Returns: 'low', 'medium', or 'high'
    """
    if direction == "above":
        if value >= high_threshold:
            return "high"
        excess_ratio = (value - threshold) / max(high_threshold - threshold, 1e-6)
    else:  # below
        if value <= high_threshold:
            return "high"
        excess_ratio = (threshold - value) / max(threshold - high_threshold, 1e-6)

    if excess_ratio > 0.5:
        return "medium"
    return "low"


def detect_risks(
    biomechanics_timeline: list[dict],
    person_id: int = 0,
    custom_thresholds: Optional[dict] = None,
) -> list[dict]:
    """
    Scan a biomechanics timeseries for threshold violations indicating ACL risk.

    Args:
        biomechanics_timeline: list of frame dicts from compute_biomechanics_timeline(),
            each containing frame_seq, timestamp_s, and angle values.
        person_id: the tracked person ID these frames belong to.
        custom_thresholds: optional dict to override default thresholds.
            Format: {"knee_valgus": 14.0, "knee_flexion_low": 25.0, ...}

    Returns:
        list of risk event dicts:
            - frame_seq: int
            - timestamp_s: float
            - person_id: int
            - event_type: str
            - severity: 'low' | 'medium' | 'high'
            - description: str
            - metric_name: str
            - metric_value: float
            - threshold: float
    """
    events = []
    thresholds = copy.deepcopy(THRESHOLDS)

    # Apply custom thresholds if provided
    if custom_thresholds:
        for key, val in custom_thresholds.items():
            if key in thresholds:
                thresholds[key]["value"] = val

    for frame_data in biomechanics_timeline:
        frame_seq = frame_data.get("frame_seq", 0)
        timestamp_s = frame_data.get("timestamp_s", 0.0)

        for rule_name, rule in thresholds.items():
            threshold_val = rule["value"]
            direction = rule["direction"]
            event_type = rule["event_type"]
            high_threshold = rule["severity_high"]
            desc_template = rule["description_template"]

            for metric_name in rule["metrics"]:
                value = frame_data.get(metric_name)
                if value is None:
                    continue

                # Check threshold violation
                violated = False
                if direction == "above" and value > threshold_val:
                    violated = True
                elif direction == "below" and value < threshold_val:
                    violated = True

                if not violated:
                    continue

                side = _side_from_metric(metric_name)
                severity = _determine_severity(value, threshold_val, high_threshold, direction)

                description = desc_template.format(
                    side=side,
                    value=value,
                    frame=frame_seq,
                )

                events.append({
                    "frame_seq": frame_seq,
                    "timestamp_s": round(timestamp_s, 4),
                    "person_id": person_id,
                    "event_type": event_type,
                    "severity": severity,
                    "description": description,
                    "metric_name": metric_name,
                    "metric_value": round(value, 2),
                    "threshold": threshold_val,
                })

    # Sort by frame_seq, then severity (high first)
    severity_order = {"high": 0, "medium": 1, "low": 2}
    events.sort(key=lambda e: (e["frame_seq"], severity_order.get(e["severity"], 3)))

    logger.info(f"Detected {len(events)} risk events for person {person_id} "
                f"across {len(biomechanics_timeline)} frames")

    return events


def get_thresholds() -> dict:
    """Return the current threshold configuration for display in the UI."""
    return {
        "knee_valgus": THRESHOLDS["knee_valgus"]["value"],
        "knee_flexion_min": THRESHOLDS["knee_flexion_low"]["value"],
        "trunk_lateral_flexion": THRESHOLDS["trunk_lateral_flexion"]["value"],
        "hip_abduction": THRESHOLDS["hip_abduction"]["value"],
    }
