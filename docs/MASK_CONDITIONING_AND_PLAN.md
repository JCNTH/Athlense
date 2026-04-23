# Mask Conditioning — Viability & Revised Implementation Plan

**Date:** 2026-04-16
**Owner:** Athlense
**Question from Soyong:** Can SAM 3D Body take segmentation masks? If so, is SAM2/SAM3 → masks a viable first path for the person-person collision problem?

---

## TL;DR

1. **Yes, SAM 3D Body accepts masks.** Confirmed at [sam_3d_body_estimator.py:68-148](../sam-3d-body/sam_3d_body/sam_3d_body_estimator.py#L68-L148) — zero-shot usable with the current `facebook/sam-3d-body-dinov3` checkpoint.
2. **But masks alone will NOT fix our main problem.** Our dominant failure is **NMS-level detection drop** (vitdet suppresses one of two overlapping bboxes). Masks are consumed AFTER detection — they cannot resurrect a person who was never detected.
3. **Masks are still worth doing, just not first.** Expected ceiling per the literature: ~3–5 mm PA-MPJPE improvement on crops where a second athlete overlaps the target. Good refinement, not a fix for the drop.
4. **Correct first move:** lower vitdet's NMS IoU threshold (0.3 → 0.5–0.7) or run an external detector with a permissive NMS config, then pass explicit bboxes into SAM 3D. This alone likely recovers the missing player.
5. **Fix the MHR70 vs SMPL-X joint-index mismatch in `biomechanics.py` before any baseline measurement** — or baseline angles will be garbage.

Karpathy guideline applied: we do not blindly follow Soyong's suggestion. Masks help quality *inside* a crop; they do not help recall *across* crops. The failure we showed (player thrown away) is recall.

---

## What masks actually do (technical)

- SAM 3D Body is a promptable SAM-family architecture. Prompts include 2D keypoints AND per-person segmentation masks, encoded into tokens that cross-attend to DINOv3 features inside each crop.
- Masks were part of training (per Meta blog), so `use_mask=True` is zero-shot with the public checkpoint.
- In `SAM3DBodyEstimator.process_one_image`, masks are either:
  - passed explicitly (pre-computed from SAM2/SAM3/anything), OR
  - generated on-the-fly by a `HumanSegmentor` (internal SAM2 wrapper) when `use_mask=True`.
- Our backend currently passes `human_segmentor=None` in all three inference paths: [backend/services/sam3d_service.py:63](../backend/services/sam3d_service.py#L63), remote `server.py:54`, and [backend/scripts/infer_and_render.py](../backend/scripts/infer_and_render.py).

## Expected impact on our five failure modes

| Failure mode | Masks help? | Why |
|---|---|---|
| NMS merges two bboxes → one player dropped | **No** | Masks are per-bbox; no bbox → no mask slot. Fix must be at detector level. |
| Second player's pixels bleed into target crop (feature pollution) | **Yes, modestly** | This is exactly what mask-prompting was designed for. ~3–5 mm PA-MPJPE gain per person on cluttered crops. |
| Two meshes interpenetrate | **No** | No collision loss; need CRMH-style SDF or a joint model (PromptHMR). |
| Wrong relative depth between persons | **No** | Per-crop weak-perspective `cam_t`. Masks don't add a shared scale. |
| Tracker ID swap on overlap frames | **No** | Pure tracker-layer bug. |

---

## Alternatives — compiled list (ranked by fit for Athlense)

| Rank | Method | Venue/Year | Core idea | Contact metric | Output | License | Integration cost |
|---|---|---|---|---|---|---|---|
| 1 | **PromptHMR** ([arXiv 2504.06397](https://arxiv.org/abs/2504.06397), [code](https://github.com/yufu-wang/PromptHMR)) | CVPR 2025 | Whole-image transformer + explicit **person-person attention** | Hi4D **39.5 mm**, CHI3D **45.3 mm** Pair-PA-MPJPE | SMPL-X | Research-only | Medium; SMPL-X drop-in for our biomechanics |
| 2 | **Multi-HMR** ([arXiv 2402.14654](https://arxiv.org/abs/2402.14654)) | ECCV 2024 | Single-shot whole-image; no per-crop → **sidesteps NMS entirely** | Hi4D 80.6 mm | SMPL-X | CC-BY-NC (research ok) | Low |
| 3 | **CRMH SDF collision loss** ([arXiv 2006.08586](https://arxiv.org/abs/2006.08586)) | CVPR 2020 | SDF-based interpenetration penalty + depth-ordering loss | Pre-Hi4D era | SMPL | Open | Low — reuse as post-hoc optimizer (~200 LOC) |
| 4 | **CameraHMR** ([project](https://camerahmr.is.tue.mpg.de/)) | 3DV 2025 | Full-perspective pinhole + HumanFoV intrinsics | 3DPW PA-MPJPE 35.1 mm | SMPL | MPI academic | Low-medium — fixes weak-perspective limitation |
| 5 | **SAM-Body4D** ([arXiv 2512.08406](https://arxiv.org/abs/2512.08406)) | Dec 2025 | Training-free wrapper: SAM3 masklets + Diffusion-VAS amodal + SAM 3D | None (qualitative only) | Same as 3DB | Meta research | Low — built on our exact stack; no published numbers |
| 6 | **BEV / TRACE** ([code](https://github.com/Arthur151/ROMP)) | CVPR 2022 / 2023 | Bird's-eye depth map; TRACE = 5D space+time+ID | 3DPW standard | SMPL | Apache 2.0 | Low; well-documented |
| 7 | **MultiPhys** ([arXiv 2404.11987](https://arxiv.org/html/2404.11987v1)) | 2024 | Physics-aware, non-interpenetration via simulation | Contact eval | SMPL | Open | High; overkill for first pass |
| 8 | **Fine-tune SAM 3D Body on Harmony4D + CHI3D with contact loss** | Research | — | — | — | — | Highest effort, highest publishable value |

Datasets for eval / fine-tuning:
- **Hi4D** ([arXiv 2303.15380](https://arxiv.org/abs/2303.15380)) — gold standard for pair metrics
- **Harmony4D** (NeurIPS 2024, [arXiv 2410.20294](https://arxiv.org/abs/2410.20294)) — **in-the-wild** contact, 1.66M images, MMA/wrestling/dancing; already partially used to train SAM 3D Body
- **CHI3D** — studio MoCap complement to Hi4D
- **SoccerNet-v3D** ([arXiv 2504.10106](https://arxiv.org/html/2504.10106v1)) — broadcast-soccer scene 3D
- **AthletePose3D** ([arXiv 2503.07499](https://arxiv.org/html/2503.07499v1)) — 1.3M frames, 12 sports

SAM2 vs SAM3 for mask generation: use **SAM2** — SAM3 runs ~5–6 FPS on H200, SAM2 runs ~30+ FPS. Athlense needs frame-rate-tolerant throughput.

---

## Revised implementation plan (post-review)

Assumptions:
- We have 1–2 weeks of focused work.
- Our goal is for both players to survive a tackle, appear in correct relative 3D, and keep stable IDs. Biomechanics angles must be computed on correct joints.
- Reviewer feedback (architect agent) has been incorporated: phases reordered, PHASE 1 deferred, PHASE 5 descoped, PHASE 6 cut.

**Success criteria (all must hold on 5 tackle test frames + Neymar clip):**
1. Both players preserved across contact frames (binary).
2. Person IDs stable across tackle (no mid-tackle swap).
3. Meshes do not grossly interpenetrate (visual grading on 10 frames).
4. Knee-valgus / flexion computed from MHR70 indices, not SMPL-X indices.
5. Per-frame instrumentation log shows `detections_pre_nms == detections_post_nms` on contact frames.

### PHASE −1 — Joint indices + instrumentation (0.5 day, do first)
- Add `joint_format: str = "mhr70" | "smplx"` parameter to [backend/services/biomechanics.py](../backend/services/biomechanics.py). Mirror the MHR70 index constants already in [backend/main.py:1961-1963](../backend/main.py#L1961-L1963).
- Add instrumentation to `infer_and_render.py`: log per-frame JSONL with `detections_pre_nms`, `detections_post_nms`, `meshes_returned`, `bbox_ious_pairwise`. This single line will tell us "drop at NMS" vs "drop at HMR".
- Gate: without this, baseline metrics mean nothing.

### PHASE 0 — Baseline + disk cleanup (0.5 day)
- Reclaim disk on CMU GPU to ≥30% free (currently 96% full → 156 GB free). Identify large artifacts (`~/Code` clutter, `/tmp`, conda pkg cache).
- Assemble the 5-frame contact test set: (a) Neymar tackle, (b) slide tackle (horizontal body), (c) header with 3+ players, (d) goalkeeper dive, (e) single-person sanity frame.
- Snapshot current outputs. Include model checkpoint hash + git SHA in run metadata.
- Write regression harness: runs all test frames end-to-end, emits JSONL report with success criteria 1–5.

### PHASE 1 — External detector / NMS fix (2–3 days) ← THE MAIN FIX
- On the remote: run YOLO11x (ultralytics 8.4.24 is already installed) with `iou=0.5, conf=0.3, classes=[0]` before SAM 3D. Pass bboxes explicitly into `estimator.process_one_image(img, bboxes=yolo_boxes, bbox_thr=0.0)`.
- Also test: keep vitdet but expose its NMS threshold and bump to 0.5. Compare.
- Known YOLO11 weakness on horizontal bodies (slide tackles, dives) — include those frames explicitly in regression.
- Feature flag: `USE_EXTERNAL_DETECTOR=1`.
- **Exit gate:** success criteria 1 and 5 pass on the 5-frame test set.

### PHASE 2 — Mask conditioning via SAM2 (2 days)
- On CMU GPU: `pip install "segment-anything-2"` (or the Meta reference repo) in `sam_3d_body` env. Download SAM2 Hiera-L checkpoint (~1.2 GB). Requires disk gate from PHASE 0.
- Wire `HumanSegmentor(name="sam2", ...)` into `server.py`. Enable only when `len(bboxes) > 1` (cost saving).
- Cache masks to `/tmp/athlense-masks/<video_id>/<frame_idx>.npz` to avoid re-running SAM2 on each regression sweep.
- Feature flag: `USE_SAM2_MASKS=1`.
- **Exit gate:** per-person PA-MPJPE improves measurably on cluttered crops; no regression on single-person frames.

### PHASE 3 — Joint-index dispatch validation (0.5 day)
Already landed in PHASE −1; here we just confirm the `joint_format` path through the regression harness is clean and that the ACL-pilot path still uses MHR70 as before.

### PHASE 4 — BoT-SORT tracker swap (3 days)
- `pip install boxmot` in the **local backend** conda env (not GPU).
- Replace body of `tracker_service.track_persons()` with `boxmot.BoTSORT` while preserving input/output shape.
- Skip ReID initially (same-team jersey ambiguity is its own problem; add only with OCR fallback).
- Feature flag: `USE_BOTSORT=1`.
- **Exit gate:** success criterion 2 passes.

### PHASE 5 — Interaction-detector sanity (1 day)
- 3-frame median filter on COM series in [interaction_detector.py:78](../backend/services/interaction_detector.py#L78).
- Clamp closing-speed to ≤**10 m/s** (human sprint top ~10 m/s, not 15).
- Simple per-frame ankle-midpoint anchoring in camera frame (NOT full ground-plane RANSAC — that was a research project in disguise).
- **Exit gate:** no impossible closing-speed spikes in log.

### PHASE 6 — CRMH SDF post-hoc (stretch, 2 days)
Only if PHASES 1–5 leave visible interpenetration. Reuse the CRMH CUDA SDF kernel + ~200 LOC of optimization around each person's root translation (pose held fixed). Run for 50–100 iters per contact frame.

### Explicitly cut / deferred
- **Full PromptHMR migration** — separate research spike. Cost was wildly underestimated in the original plan (labeled 1–2 weeks but realistically 4–6).
- **Full RANSAC ground-plane depth normalization** — broadcast cameras pan/zoom, the ground plane drifts. 90% of the benefit comes from ankle-midpoint anchoring per frame.
- **ReID-enabled BoT-SORT** — deferred until there's a jersey-number OCR fallback.
- **Harmony4D fine-tune** — separate research milestone. High ROI (54.8% PVE gain in HMR2.0 fine-tune) but not for this sprint.

---

## Risk register

| # | Risk | Likelihood | Mitigation |
|---|------|------------|------------|
| 1 | YOLO11 misses horizontal bodies (slide tackles) | Med | Include slide-tackle frames in PHASE 0; fallback to vitdet-nms=0.5 variant |
| 2 | CMU disk fills mid-experiment | High (96% full) | Gate at PHASE 0; add 85% alert |
| 3 | SAM2 + YOLO11 + SAM 3D blows latency budget | Med | Cap `max_persons_per_frame=8`, 2s frame timeout |
| 4 | Weak-perspective `cam_t` fundamentally limits inter-person depth | Med-High | Honest limitation; document; real fix is CameraHMR or PromptHMR |
| 5 | BoT-SORT still swaps IDs with uniform jerseys | Med | Defer ReID; add tracklet-merge by 3D COM continuity in PHASE 5 |
| 6 | Persistent FastAPI on remote silently crashes | Med | Add systemd watchdog / nvidia-smi cron that kills idle-with-VRAM processes |

## Rollback strategy

Each phase lands behind a feature flag (`USE_EXTERNAL_DETECTOR`, `USE_SAM2_MASKS`, `USE_BOTSORT`). Regression harness runs flag-on vs flag-off on every change. No phase deletes the old path until the next phase ships green.

---

## v2 addendum — Merged ACL-pilot flow (2026-04-16, post CVPR reviewer pass)

### Context
We now have two working GPU paths:
- **Flow A**: `/acl-pilot/analyze` → `backend/scripts/infer_and_render.py` — YOLO(Mac) → user-picks-2-bboxes → SAM 3D (no masks). Solves PHASE 1 (detection drop) by construction.
- **Flow B**: `/inference/{run_id}/stages` → `backend/scripts/per_frame_sweep.py` — YOLO(GPU) → SAM 2 image segmentor → SAM 3D twice (no-mask vs with-mask) for diagnostic. Empirically validates PHASE 2.

This addendum **merges them into one**: ACL-pilot UI stays, GPU script gains SAM 2 video propagation + mask-conditioned SAM 3D.

### What changes vs Phase 2 of the main plan
- Phase 2 proposed `HumanSegmentor` (SAM 2 image segmentor) inside `server.py`. That path stays viable for the persistent FastAPI server but the ACL-pilot flow is SSH-per-job, not server-based. We instead extend `infer_and_render.py` directly.
- Temporal tracking: SAM 2 **video predictor** (`sam2.build_sam2_video_predictor`, weights already at `~/Code/samurai/sam2/checkpoints/sam2.1_hiera_large.pt`) seeded with the 2 user-picked bboxes at the anchor frame, propagated both directions. This replaces the need for a tracker in the 2-player case.

### CVPR-reviewer-driven revisions (merged into implementation)

| # | Reviewer flag | What we build |
|---|---|---|
| W1 | SAM 2 ID drift between same-kit players | Every K=10 frames run fresh YOLO + Hungarian-match; if assignment flips, flag `swap_event` in results.json and re-seed SAM 2 state |
| W2 | Don't delete Flow B until ablation proves mask helps | Keep `per_frame_sweep.py` as dev tool; add opt-in `--ablation` flag to `infer_and_render.py` that runs SAM 3D twice and logs Δ-per-person joints |
| W3 | Per-crop `cam_t` depth mismatch unfixed | Out of scope for this merge. Claim narrowed to **"occlusion-robust per-person recovery"**, not inter-person contact geometry. Listed as Phase 7 future work. |
| W4 | Tight mask-bbox vs SAM 3D's bbox-scale prior | Feed YOLO bbox to `bboxes=`, SAM 2 mask to `masks=`. Do NOT tighten bboxes from masks. If no YOLO match: loose-dilate the mask bbox to `1.25×` aspect-matched (fallback only) |
| W5 | No validation protocol | 20-clip contact test set with RTMPose-x pseudo-GT; metrics: PA-MPJPE, ID-swap rate, masked-vs-unmasked Δ, retention. Deferred to Phase 8 (post-implementation). |

### Merged pipeline (GPU side, one call)

```
infer_and_render.py
  ├─ load SAM 3D-Body (existing)
  ├─ load YOLO11x (new — used per-frame for W1 + W4)
  ├─ load SAM 2 video predictor (new)
  │
  ├─ Seed: predictor.init_state(frames_dir)
  │        add_new_points_or_box(state, anchor_frame_seq, obj_id=0, box=bbox_P0)
  │        add_new_points_or_box(state, anchor_frame_seq, obj_id=1, box=bbox_P1)
  │        masks = {}; for (f, ids, logits) in propagate_in_video(state, bidirectional=True):
  │                        masks[f] = {id: (logit>0).cpu().numpy() for id, logit in zip(ids, logits)}
  │
  └─ For each frame seq f in extracted set:
       ├─ yolo_boxes_f = yolo.predict(img, classes=[0], conf>=0.3)
       ├─ For each obj_id in masks[f]:
       │    mask = masks[f][obj_id]
       │    if mask_area(mask) < 800 or sam2_score < 0.5: mark as "lost"; skip person
       │    mask_bbox = rect_from(mask)
       │    yolo_bbox = hungarian_match(yolo_boxes_f, mask_bbox, iou≥0.3) OR loose_dilate(mask_bbox)
       │    bbox_for_sam3d[obj_id] = yolo_bbox
       │
       ├─ if f % 10 == 0: run swap detector (Hungarian on fresh yolo ↔ sam2 obj_id assignment)
       │    if swap: log + re-seed SAM 2 state from current yolo
       │
       ├─ outputs = estimator.process_one_image(img,
       │                bboxes=[bbox_for_sam3d[0], bbox_for_sam3d[1]],
       │                masks=[masks[f][0], masks[f][1]],
       │                use_mask=True)
       │
       ├─ render per-person pyrender mesh on shared canvas
       │
       └─ if --ablation: also run process_one_image without masks; log Δ-joints
```

### Files touched

| File | Change |
|---|---|
| `backend/scripts/infer_and_render.py` | SAM 2 video predictor, YOLO per-frame, mask-conditioned SAM 3D, anchor-bbox args, swap detector, optional ablation side-output |
| `backend/services/ssh_sam3d.py` | Forward `anchor_frame_seq` + bboxes JSON; parse `PROGRESS:sam2:`, `PROGRESS:sam3d:` |
| `backend/main.py` `/acl-pilot/analyze` | Accept `anchor_frame` in request, map to closest extracted seq, pass through; SSE steps: `extracting → sam2_tracking → sam3d_inferring → biomechanics → risks → saving` |
| `athlense-app/src/lib/api.ts` | `streamAnalysis` gets `anchorFrame` param |
| `athlense-app/src/app/acl-pilot/page.tsx` | `handleAnalyze` reads `detectFrame`, passes as `anchorFrame` |

### Deprecation / cleanup (follow-up, NOT this round)
- `stages_service.py` + `/inference/{run_id}/stages` endpoint + `stage_frames` table — after v2 lands green.
- UI "Pipeline Stages →" link — after results page verifies ablation data from merged flow.

### Acceptance gates for v2 merge (before declaring done)
1. Existing ACL-pilot UI still works for clips without picked bboxes (graceful fallback).
2. 2-player Neymar clip runs end-to-end with masks; overlay video shows both meshes stable across contact.
3. `results.json` includes `swap_events`, `tracker_health`, `persons[*].mask_score` per frame.
4. If `--ablation` flag set, `persons[*].joint_positions_nomask` is also present (Δ-able vs `joint_positions`).
5. PHASE -1 joint-index fix still respected — biomechanics treats MHR70.

---

## Sources (selected)

- Meta AI blog — SAM 3D: <https://ai.meta.com/blog/sam-3d/>
- SAM 3D Body on HF: <https://huggingface.co/facebook/sam-3d-body-dinov3>
- PromptHMR: <https://arxiv.org/abs/2504.06397>
- Multi-HMR: <https://arxiv.org/abs/2402.14654>
- CRMH: <https://arxiv.org/abs/2006.08586>
- Hi4D: <https://arxiv.org/abs/2303.15380>
- Harmony4D: <https://arxiv.org/abs/2410.20294>
- CameraHMR: <https://camerahmr.is.tue.mpg.de/>
- SAM-Body4D: <https://arxiv.org/abs/2512.08406>
- SoccerNet-v3D: <https://arxiv.org/html/2504.10106v1>
- AthletePose3D: <https://arxiv.org/html/2503.07499v1>
- SAM3 vs SAM2 speed: <https://github.com/facebookresearch/sam3/issues/425>
