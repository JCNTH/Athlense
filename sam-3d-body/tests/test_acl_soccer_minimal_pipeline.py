import tempfile
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acl_soccer_minimal_pipeline import (
    box_iou,
    frame_risk_score,
    is_metrics_frame_valid,
    manual_review_passes,
    review_consensus_matches,
    select_candidate_frame,
    track_box,
    validate_manifest_item,
    write_professor_update,
    write_summary_csv,
)


class ValidateManifestItemTests(unittest.TestCase):
    def test_requires_seed_frame_and_initial_bbox(self):
        item = {
            "name": "clip_a",
            "video_path": "/tmp/clip.mp4",
            "context_start_frame": 0,
            "context_end_frame": 100,
            "start_frame": 10,
            "end_frame": 20,
            "injured_side": "right",
            "view_type": "live",
            "phase_anchor": "IC_to_IF",
            "scenario_tag": "pressing_tackling_clear_1v1",
            "expected_outcome": "usable",
            "failure_risk": "overlap",
            "notes": "test",
        }

        with self.assertRaises(ValueError):
            validate_manifest_item(item)

    def test_requires_seed_frame_to_match_dense_window_start(self):
        item = {
            "name": "clip_a",
            "video_path": "/tmp/clip.mp4",
            "context_start_frame": 0,
            "context_end_frame": 100,
            "seed_frame": 11,
            "start_frame": 10,
            "end_frame": 20,
            "injured_side": "right",
            "view_type": "live",
            "phase_anchor": "IC_to_IF",
            "initial_bbox": [1, 2, 3, 4],
            "scenario_tag": "pressing_tackling_clear_1v1",
            "expected_outcome": "usable",
            "failure_risk": "overlap",
            "notes": "test",
        }

        with self.assertRaises(ValueError):
            validate_manifest_item(item)


class TrackingTests(unittest.TestCase):
    def test_iou_is_one_for_identical_boxes(self):
        self.assertEqual(box_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)

    def test_track_box_marks_lost_when_overlap_is_too_small(self):
        previous = [0, 0, 100, 100]
        candidates = [
            [80, 80, 180, 180],
            [200, 200, 260, 260],
        ]

        tracked, matched = track_box(previous, candidates, width=300, height=300)

        self.assertFalse(matched)
        self.assertEqual(tracked, previous)


class MetricsValidationTests(unittest.TestCase):
    def test_all_zero_metrics_are_rejected(self):
        metrics = {
            "knee_valgus_l": 0.0,
            "knee_valgus_r": 0.0,
            "knee_flexion_l": 0.0,
            "knee_flexion_r": 0.0,
            "hip_flexion_l": 0.0,
            "hip_flexion_r": 0.0,
            "trunk_lateral_flexion": 0.0,
        }

        self.assertFalse(is_metrics_frame_valid(metrics))

    def test_candidate_frame_rejects_unsupported_single_frame_spike(self):
        frames = [
            {"frame_seq": 100, "metrics": {"knee_valgus_l": 5.0, "knee_valgus_r": 4.0, "knee_flexion_l": 45.0, "knee_flexion_r": 44.0, "hip_flexion_l": 35.0, "hip_flexion_r": 36.0, "trunk_lateral_flexion": 6.0}},
            {"frame_seq": 101, "metrics": {"knee_valgus_l": 35.0, "knee_valgus_r": 5.0, "knee_flexion_l": 10.0, "knee_flexion_r": 42.0, "hip_flexion_l": 30.0, "hip_flexion_r": 35.0, "trunk_lateral_flexion": 10.0}},
            {"frame_seq": 102, "metrics": {"knee_valgus_l": 6.0, "knee_valgus_r": 5.0, "knee_flexion_l": 43.0, "knee_flexion_r": 41.0, "hip_flexion_l": 36.0, "hip_flexion_r": 37.0, "trunk_lateral_flexion": 7.0}},
            {"frame_seq": 103, "metrics": {"knee_valgus_l": 16.0, "knee_valgus_r": 5.0, "knee_flexion_l": 26.0, "knee_flexion_r": 40.0, "hip_flexion_l": 33.0, "hip_flexion_r": 36.0, "trunk_lateral_flexion": 9.0}},
            {"frame_seq": 104, "metrics": {"knee_valgus_l": 15.0, "knee_valgus_r": 5.0, "knee_flexion_l": 28.0, "knee_flexion_r": 39.0, "hip_flexion_l": 34.0, "hip_flexion_r": 35.0, "trunk_lateral_flexion": 8.0}},
        ]

        self.assertEqual(select_candidate_frame(frames), 103)

    def test_frame_risk_score_uses_injured_side_when_known(self):
        metrics = {
            "knee_valgus_l": 18.0,
            "knee_valgus_r": 4.0,
            "knee_flexion_l": 42.0,
            "knee_flexion_r": 20.0,
            "hip_flexion_l": 35.0,
            "hip_flexion_r": 34.0,
            "trunk_lateral_flexion": 8.0,
        }

        self.assertEqual(frame_risk_score(metrics, injured_side="right"), 1)
        self.assertEqual(frame_risk_score(metrics, injured_side="left"), 1)


class ReviewAndOutputTests(unittest.TestCase):
    def test_review_consensus_mismatch_is_rejected(self):
        window = {
            "injured_side": "right",
            "view_type": "live",
            "phase_anchor": "IC_to_IF",
        }
        review = {
            "seed_confirms_target_athlete": True,
            "usable_for_metrics": True,
            "identity_checks": {
                "seed_frame": True,
                "mid_frame": True,
                "last_frame": True,
                "post_overlap_checks": [],
            },
            "view_consensus": "replay",
            "phase_consensus": "IC_to_IF",
            "injured_side_consensus": "right",
        }

        self.assertTrue(manual_review_passes(review))
        self.assertFalse(review_consensus_matches(window, review))

    def test_write_summary_csv_handles_extra_result_fields(self):
        result = {
            "clip": "clip_a",
            "scenario_tag": "clear_1v1",
            "window_frames": "10:20",
            "fit_quality": "usable",
            "failure_reason": "",
            "candidate_frame": 14,
            "peak_knee_valgus": 16.2,
            "min_knee_flexion": 27.4,
            "risk_event_count": 2,
            "takeaway": "usable clip",
            "view_type": "live",
            "expected_outcome": "usable",
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            path = write_summary_csv([result], tmpdir)
            content = Path(path).read_text(encoding="utf-8")

        self.assertIn("clip,scenario_tag,window_frames,fit_quality", content)
        self.assertIn("clip_a", content)

    def test_professor_update_does_not_overclaim_without_usable_live_clip(self):
        results = [
            {
                "clip": "clip_limited",
                "scenario_tag": "crowded",
                "window_frames": "10:20",
                "fit_quality": "limited",
                "failure_reason": "track_lost",
                "candidate_frame": None,
                "peak_knee_valgus": None,
                "min_knee_flexion": None,
                "risk_event_count": 0,
                "view_type": "replay",
                "expected_outcome": "limited",
                "takeaway": "Window was not reliable enough for quantitative interpretation.",
            }
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = write_professor_update(results, tmpdir)
            content = Path(path).read_text(encoding="utf-8")

        self.assertNotIn("pattern-consistent with the literature", content)
        self.assertIn("not reliable enough for quantitative interpretation", content)


if __name__ == "__main__":
    unittest.main()
