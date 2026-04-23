"""Multi-person tracking service — IoU-based tracker (stub for BoT-SORT replacement).

Tracks persons across video frames by matching bounding boxes with highest IoU overlap.
Assigns persistent person IDs that remain consistent across frames.
"""
import logging
from typing import Optional

logger = logging.getLogger(__name__)


def _compute_iou(box_a: list, box_b: list) -> float:
    """
    Compute Intersection over Union between two bounding boxes.

    Args:
        box_a: [x1, y1, x2, y2]
        box_b: [x1, y1, x2, y2]

    Returns:
        IoU value between 0 and 1
    """
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    if intersection == 0:
        return 0.0

    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def track_persons(
    detections_per_frame: list[list[dict]],
    iou_threshold: float = 0.3,
    max_age: int = 5,
) -> dict:
    """
    Track persons across video frames using IoU-based matching.

    Args:
        detections_per_frame: list of frames, each containing list of detection dicts.
            Each detection must have 'bbox' key ([x1, y1, x2, y2]) and optionally 'confidence'.
        iou_threshold: minimum IoU to consider a match (default 0.3)
        max_age: number of frames a track can survive without a match before being dropped

    Returns:
        dict with:
            'tracked_persons': list of {
                'person_id': int,
                'frame_start': int,
                'frame_end': int,
                'total_frames': int,
                'avg_confidence': float,
                'bbox_history': list of (frame_idx, bbox)
            }
            'assignments': list (per frame) of list of {
                'person_id': int,
                'bbox': [x1, y1, x2, y2],
                'confidence': float,
                'detection_idx': int (index into original detections_per_frame)
            }
    """
    # Active tracks: person_id -> {last_bbox, last_frame, confidences, frame_start, bbox_history}
    active_tracks: dict[int, dict] = {}
    next_person_id = 0

    # Per-frame assignments
    assignments: list[list[dict]] = []

    for frame_idx, detections in enumerate(detections_per_frame):
        frame_assignments = []

        if not detections:
            assignments.append(frame_assignments)
            # Age out stale tracks
            stale_ids = [
                pid for pid, track in active_tracks.items()
                if frame_idx - track["last_frame"] > max_age
            ]
            for pid in stale_ids:
                del active_tracks[pid]
            continue

        # Build cost matrix: for each detection, find best matching track
        unmatched_detections = list(range(len(detections)))
        matched_pairs = []  # (detection_idx, person_id, iou)

        if active_tracks:
            # Compute IoU between all detections and all active tracks
            track_ids = list(active_tracks.keys())
            iou_matrix = []

            for det_idx in range(len(detections)):
                det_bbox = detections[det_idx]["bbox"]
                row = []
                for pid in track_ids:
                    iou = _compute_iou(det_bbox, active_tracks[pid]["last_bbox"])
                    row.append(iou)
                iou_matrix.append(row)

            # Greedy matching: pick highest IoU pairs first
            used_dets = set()
            used_tracks = set()

            # Flatten and sort all pairs by IoU descending
            pairs = []
            for d_idx in range(len(detections)):
                for t_idx, pid in enumerate(track_ids):
                    if iou_matrix[d_idx][t_idx] >= iou_threshold:
                        pairs.append((iou_matrix[d_idx][t_idx], d_idx, t_idx, pid))

            pairs.sort(key=lambda x: x[0], reverse=True)

            for iou_val, d_idx, t_idx, pid in pairs:
                if d_idx in used_dets or t_idx in used_tracks:
                    continue
                matched_pairs.append((d_idx, pid))
                used_dets.add(d_idx)
                used_tracks.add(t_idx)

            unmatched_detections = [i for i in range(len(detections)) if i not in used_dets]

        # Update matched tracks
        for det_idx, person_id in matched_pairs:
            det = detections[det_idx]
            bbox = det["bbox"]
            conf = det.get("confidence", 0.9)

            active_tracks[person_id]["last_bbox"] = bbox
            active_tracks[person_id]["last_frame"] = frame_idx
            active_tracks[person_id]["confidences"].append(conf)
            active_tracks[person_id]["bbox_history"].append((frame_idx, bbox))

            frame_assignments.append({
                "person_id": person_id,
                "bbox": bbox,
                "confidence": conf,
                "detection_idx": det_idx,
            })

        # Create new tracks for unmatched detections
        for det_idx in unmatched_detections:
            det = detections[det_idx]
            bbox = det["bbox"]
            conf = det.get("confidence", 0.9)

            person_id = next_person_id
            next_person_id += 1

            active_tracks[person_id] = {
                "last_bbox": bbox,
                "last_frame": frame_idx,
                "frame_start": frame_idx,
                "confidences": [conf],
                "bbox_history": [(frame_idx, bbox)],
            }

            frame_assignments.append({
                "person_id": person_id,
                "bbox": bbox,
                "confidence": conf,
                "detection_idx": det_idx,
            })

        assignments.append(frame_assignments)

        # Age out stale tracks
        stale_ids = [
            pid for pid, track in active_tracks.items()
            if frame_idx - track["last_frame"] > max_age
        ]
        for pid in stale_ids:
            del active_tracks[pid]

    # Build tracked persons summary
    # Collect all track info (active + already removed via aging)
    all_tracks: dict[int, dict] = {}
    for frame_idx, frame_assigns in enumerate(assignments):
        for assign in frame_assigns:
            pid = assign["person_id"]
            if pid not in all_tracks:
                all_tracks[pid] = {
                    "person_id": pid,
                    "frame_start": frame_idx,
                    "frame_end": frame_idx,
                    "confidences": [],
                    "bbox_history": [],
                }
            all_tracks[pid]["frame_end"] = frame_idx
            all_tracks[pid]["confidences"].append(assign["confidence"])
            all_tracks[pid]["bbox_history"].append((frame_idx, assign["bbox"]))

    tracked_persons = []
    for pid, track in sorted(all_tracks.items()):
        tracked_persons.append({
            "person_id": track["person_id"],
            "frame_start": track["frame_start"],
            "frame_end": track["frame_end"],
            "total_frames": len(track["confidences"]),
            "avg_confidence": round(sum(track["confidences"]) / len(track["confidences"]), 4),
            "bbox_history": track["bbox_history"],
        })

    logger.info(f"Tracked {len(tracked_persons)} persons across {len(detections_per_frame)} frames")

    return {
        "tracked_persons": tracked_persons,
        "assignments": assignments,
    }
