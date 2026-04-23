# Person-to-Person Collision Problem — Research & Fix Plan

**Status (2026-04-16):** Confirmed blocker for tackle/cutting biomechanics.
**Impact:** We lose the exact frames the ASICS/ACL research cares about.

---

## Symptom

In contact frames (tackles, slide challenges, jumping headers), the pipeline:
1. Keeps only ONE of the two interacting players.
2. Produces a 3D mesh that looks geometrically wrong (limbs from both players fused into one, wrong depth, wrong pose).
3. Downstream biomechanics and interaction-detection metrics become unreliable.

96% of soccer ACL injuries show knee valgus at injury frame; 85% are contact or indirect-contact. This is the moment we need to analyze — and the moment the pipeline fails hardest.

---

## Root cause: two compounding failures

### 1. Detection-level drop (the "throws one player away" part)

**File:** [backend/scripts/infer_and_render.py:125-128](../backend/scripts/infer_and_render.py#L125-L128) and SAM 3D's internal `vitdet`.

- The main `/clips/{clip_id}/infer` path does not pre-detect with YOLO. [backend/main.py:780](../backend/main.py#L780) calls `infer_frame(img_b64, bboxes=None)`, so SAM 3D Body's internal `vitdet` detector runs per frame.
- `vitdet` applies NMS with `nms_thr=0.3` (SAM 3D's `demo.py` defaults). When two players collide, their bboxes routinely overlap with IoU > 0.3 → NMS suppresses one detection.
- Result: one crop goes into the DINOv3 backbone, one mesh comes out. The second player is lost before reconstruction begins.

### 2. Reconstruction-level mess (the "messes up 3D" part)

**Architecture evidence:** [sam-3d-body/sam_3d_body/sam_3d_body_estimator.py](../sam-3d-body/sam_3d_body/sam_3d_body_estimator.py), `camera_head.py`.

- SAM 3D Body is **top-down per-crop**. Every detected person is independently cropped, resized, and run through the entire backbone + decoder. No cross-person attention. No collision loss. No depth-ordering constraint.
- Each person's camera translation `cam_t` is derived CLIFF-style from its own bbox:
  ```
  tz = 2 * focal / (bbox_size * s)
  ```
  where `s` is a per-crop weak-perspective scalar. Two persons physically touching can receive tz values differing by 0.5–2 m in pseudo-world space.
- The only globally shared piece of information is the camera intrinsics K from MoGe-2 (run once on the full image). Everything else — including relative depth — is stitched together from independent per-crop predictions.
- Mesh interpenetration is therefore unconstrained. When two bboxes happen to both survive detection, the two meshes can physically overlap in 3D.

### 3. Tracking-level ID swap

**File:** [backend/services/tracker_service.py:108-128](../backend/services/tracker_service.py#L108-L128)

- Greedy IoU matcher: flattens all `(detection, track)` pairs above `iou_threshold=0.3`, sorts by IoU descending, takes matches in order.
- When two bboxes overlap heavily, both candidate pairs have similar IoU → floating-point ordering determines the outcome.
- Effect: Person A's track ID migrates to Person B's bbox (and vice versa) on the contact frame. Knee-valgus/flexion time series gets corrupted mid-tackle.
- No Kalman prediction for occluded frames. `max_age = 5`: a player occluded for >5 frames is deleted and re-enters as a new `person_id`, splitting their biomechanics into two fragments.

### 4. Joint-index mismatch (separate bug, surfaced during this audit)

**Files:** [backend/scripts/infer_and_render.py:156-160](../backend/scripts/infer_and_render.py#L156-L160), [backend/services/biomechanics.py](../backend/services/biomechanics.py), [backend/main.py:1961-1963](../backend/main.py#L1961-L1963).

- `infer_and_render.py` returns `pred_keypoints_3d` in MHR70 layout (pelvis=0, left_hip=9, left_knee=11, …).
- `biomechanics.py` hardcodes SMPL-X joint indices (pelvis=0, left_hip=1, left_knee=4, …).
- The ACL-pilot path at `main.py:1961-1963` uses the correct MHR indices — so we know the correct mapping exists in the repo — but the main pipeline reads wrong joints for every angle computation.

### 5. ACL-pilot tracker bypass

**File:** [backend/main.py:1772](../backend/main.py#L1772)

The ACL-pilot path uses `pi = person.get("person_id", 0)` (frame-local sequential index) as the `person_id`. Identity resets to 0, 1, 2… every frame — zero temporal continuity. This path also passes the user-selected bboxes from frame 0 to every subsequent frame, so if a player moves out of their initial bbox the SAM 3D crop lands on empty space or a different player.

---

## Fix priorities

### Quick wins (days)

1. **External detector with explicit bboxes.** Run YOLO11 or vitdet externally with higher NMS IoU threshold (e.g., 0.7), deduplicate tracks through BoT-SORT, then pass explicit per-frame bboxes into SAM 3D via `estimator.process_one_image(img, bboxes=...)`. This kills the detection-level drop.
2. **Fix MHR70 ↔ SMPL-X joint index mismatch** in `biomechanics.py`. Add `joint_format: str = "smplx" | "mhr70"` parameter and dispatch to the right index constants. Main pipeline angles immediately become correct.
3. **Temporal smoothing in interaction detector.** 3-frame median on COM series; clamp closing-speed to ≤15 m/s before phase classification ([interaction_detector.py:78](../backend/services/interaction_detector.py#L78)).
4. **Pipe ACL-pilot path through the tracker** (`track_persons()`). Reuse the existing service — no new code needed.

### Medium (weeks)

5. **Replace IoU tracker with BoT-SORT.** Install `boxmot` (`pip install boxmot`). The schema already names `"bot-sort"` as the intended tracker; actual dispatch doesn't exist. BoT-SORT brings Kalman-predicted bboxes for occlusion gaps and optional ReID appearance matching.
6. **Cross-person depth normalization.** Per frame: fit a common ground plane to all detected ankles, project every person's `cam_t` onto it, use that shared metric frame for the interaction detector. The current `PROXIMITY_CONTACT = 0.2 m` threshold is geometrically meaningless without this.
7. **Mask conditioning.** SAM 3D accepts optional segmentation masks via the prompt encoder. Feeding SAM 3 / Diffusion-VAS amodal masks dramatically improves features under partial occlusion. The plumbing is already present in `process_one_image`.

### Long term (research contribution)

8. **Evaluate PromptHMR** (CVPR 2025, `arxiv 2504.06397`). Explicit person-person interaction attention. Scores 39.5 mm Pair-PA-MPJPE on Hi4D vs Multi-HMR's 80.6 mm — more than 2× better on exactly the contact scenario Athlense cares about. Outputs SMPL-X, so it drops into existing biomechanics.
9. **Evaluate SAM-Body4D** (Dec 2025) for temporal consistency. Handles amodal occlusion via Diffusion-VAS and smooths joint trajectories. Does NOT add inter-person reasoning — pair it with (6) if adopted.
10. **Fine-tune SAM 3D Body on Harmony4D + CHI3D with a contact/interpenetration loss.** The cleanest publishable contribution: retains 3DB's strong DINOv3/MHR single-person prior while adding what it demonstrably lacks.

---

## Benchmarks to target

- **Hi4D** (Yin et al., CVPR 2023) — 4D two-person close-contact dataset. Metric: Pair-PA-MPJPE.
- **CHI3D** (Fieraru et al.) — contact interaction annotations.
- **Harmony4D** (Khirodkar et al., NeurIPS 2024) — already in SAM 3D Body's training set; good for sanity checks.
- **SportsMOT / SoccerNet-Tracking** — for tracker evaluation specifically.

---

## Sources

- Meta AI: https://ai.meta.com/research/publications/sam-3d-body-robust-full-body-human-mesh-recovery/
- facebook/sam-3d-body-dinov3: https://huggingface.co/facebook/sam-3d-body-dinov3
- SAM-Body4D (arXiv 2512.08406): https://arxiv.org/abs/2512.08406
- PromptHMR (arXiv 2504.06397): https://arxiv.org/html/2504.06397
- Hi4D (arXiv 2303.15380): https://arxiv.org/abs/2303.15380
- Multi-HMR (naver/multi-hmr): https://github.com/naver/multi-hmr
- CRMH (collision-aware HMR, CVPR 2020)

---

## Test clip for regression

Use the Neymar World Cup 2022 injury clip (already ingested, 8 persons, 160 risk events, 28 interactions). Any fix needs to:
- Preserve all players across contact frames (no drops).
- Keep `person_id` stable through the tackle.
- Produce non-interpenetrating meshes (or at least depth-ordered correctly).
- Yield biomechanics angles computed from correct joint indices.
