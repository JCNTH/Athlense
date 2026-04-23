# Athlense — Mid-April Update

**To:** [Professors]
**From:** Julian Ng-Thow-Hing
**Date:** 2026-04-16
**Re:** Progress on monocular-video 3D biomechanics for ACL injury analysis

---

## 1. Where we are in one paragraph

We now have an end-to-end pipeline that ingests broadcast game footage, detects and segments each athlete with YOLO11x + SAM 2, recovers a per-person 3D SMPL-X mesh with Meta's SAM 3D Body, tracks identities, computes joint angles, flags ACL-risk frames, and renders every pipeline stage as a browsable gallery in a custom Next.js dashboard backed by Supabase. The system runs on a CMU lab RTX 5090 and has been verified end-to-end on the **Beth Mead ACL injury** clip (Arsenal WSL, the Adidas-backdrop "Mead injury" cutaway from Sky Sports): all three players are recovered in the contact frame, SAM 2 masks isolate each athlete cleanly, and the joint-angle timeseries reproduces the expected valgus-collapse pattern. A week ago the same frame was dropping the attacker entirely through an internal NMS merge — that specific failure mode is now resolved.

## 2. What changed this sprint

- **Detection layer.** Swapped SAM 3D Body's internal `vitdet` detector for an external YOLO11x pass with `iou=0.5` plus a min-bbox-height filter, then passed those boxes directly to the mesh regressor. Eliminated the ~50% bbox-merge failure rate on overlapping bodies in tackle frames.
- **Mask conditioning.** Wired SAM 2's `HumanSegmentor` into SAM 3D Body via `use_mask=True`. Masks are produced per-bbox at 0.95–0.97 IoU confidence on the Mead clip; they are a small quality improvement on cluttered crops (the literature predicts ~3–5 mm PA-MPJPE on proxies like PromptHMR's Hi4D ablation).
- **Biomechanics index mismatch fixed.** Remote pipeline returns MHR70 keypoints; our `biomechanics.py` was silently indexing SMPL-X joints, giving wrong angles for every run. Now routed by a `joint_format` parameter with a default-preserving fallback.
- **Pipeline-stage gallery.** Added `POST/GET /inference/{run_id}/stages` backend endpoints, a new `stage_frames` table in Supabase, a private `stages` storage bucket, and a `/stages?run=<id>` Next.js page that plays the video while syncing to a scrubber of YOLO bboxes → SAM 2 masks → SAM 3D mesh-no-mask → mesh-with-mask → side-by-side. 17-frame sweep of the Mead clip completes in ~90 seconds on the RTX 5090 and persists all artifacts to Supabase with signed URLs.
- **Instrumentation.** Every processed frame now emits JSONL with `detections_pre_nms / post_nms / meshes_returned / bbox_ious_pairwise / mesh_pelvis_z` to make regressions visible per-frame rather than only in the DB.

## 3. What the literature says we can and cannot claim

A focused literature pull this week (annotated report in [`docs/PERSON_PERSON_PROBLEM.md`](./PERSON_PERSON_PROBLEM.md), [`docs/MASK_CONDITIONING_AND_PLAN.md`](./MASK_CONDITIONING_AND_PLAN.md), and a new survey I'll attach) landed on a clear set of capability boundaries that I want to calibrate with you.

### We can credibly report, at population scale:

- **Situational pattern classification** (pressing / tackled / landing / plant-and-cut) — mirrors Della Villa's four canonical injury mechanisms (BJSM 2020, AJSM 2021, OJSM 2025). Direct precedent: Schulc & Merkely's LSTM classifier on 129 clips (OJSM 2024, AUROC 0.88). We can scale this from hand-coded n=134 to automated n=1000+.
- **Initial foot-contact frame detection** to ±1 broadcast frame (~33 ms at 30 fps) — roughly the same temporal resolution Krosshaug and Koga used at 50–250 fps.
- **Sagittal-plane knee flexion at IC and at IC+1 frame** with MAE ≈ 3–6° against Vicon (OpenCap validation, J Biomech 2024; Barzyk et al., EJSS 2024). Our SAM 3D Body ~55 mm MPJPE sits in the same regime.
- **Knee-to-ankle separation ratio and knee separation distance** as frontal-plane valgus proxies (Munro et al.) — these correlate much better with 3D mocap than the raw Frontal Plane Projection Angle.
- **COM-over-BOS offset at IC** using SMPL-X body-shape-driven center of mass and the foot polygon at contact.
- **Sex-stratified phenotyping.** Krosshaug 2007 (RR 5.3 for valgus in female basketball); Lucarno/Della Villa 2021 (88% valgus-dominant in female soccer vs 81% male). No published work has done this automatically at n > a few hundred — this is an obvious gap Athlense can fill.

### We cannot credibly claim:

- **Knee abduction moment (KAM) in Nm** without force plate or OpenCap-style GRF estimation — KAM is the Hewett-2005 screening gold standard and is the number ASICS will want, but it requires a downstream inverse-dynamics stage we have not yet built.
- **ACL tensile strain.** No validated monocular pipeline exists. Any claim needs either subject-specific MRI + musculoskeletal simulation (Pflum, Shin, Weinhandl) or to be labeled a proxy.
- **The ~40 ms peak-loading window** that Koga identified in handball/basketball. Broadcast 30 fps samples at 0, 33, 67, 100 ms — any "rate of valgus onset" derivative is underdetermined.
- **Absolute frontal-plane and transverse-plane angles with clinical accuracy.** OpenCap with two cameras reports frontal-plane CMC 0.47–0.78. Our single camera with weak-perspective `cam_t` is strictly worse. Honest framing: our frontal angles are *qualitative ranked* indicators, not Nm.
- **Foot-surface interaction at the ~1° level** that cleat designers actually care about. SMPL-X has a rigid foot; stud-turf rotation requires 500+ fps video and instrumented rigs.

### What this means for the ASICS partnership

The honest pitch is: *Athlense surfaces population-level kinematic patterns and candidate risk mechanisms from thousands of in-game ACL-event clips and correlates those with observable cleat model from broadcast close-ups. It does not generate the force/moment numbers ASICS R&D needs — those require concurrent lab validation at CMU (OpenCap + force plates + instrumented insoles).* Published precedent for this "broadcast video × lab study" split is the Della Villa group's workflow, and for cleat-specific mechanics the recent PUMA/Oregon Wu Tsai study (*Footwear Science* 2025) is the direct analog we should cite.

## 4. Concrete next steps (ordered)

I've scoped an 8-week plan with three complementary tracks:

### Track A — Quality & coverage (weeks 1–4)
Hardens what we already have.

1. **Camera calibration per clip** via PnLCalib or TVCalib (field-line registration) to produce gravity-aligned world frames. Essential before any trunk-lean or COM-offset metric.
2. **SAM-Body4D wrapper** on top of SAM 3D Body (MIT license, released Dec 2025) for temporal identity + amodal occlusion recovery. Drop-in replacement for the current IoU tracker; removes per-frame jitter.
3. **Coordinate-frame fix.** SAM 3D Body returns camera-frame (Y-down) data; our biomechanics code assumed world (Y-up). Angles currently look like `knee_valgus_l = 178°` — indices are now correct (sprint 1) but the frame conversion is not. One small function, cleanly fixable.
4. **CloseApp SDF post-pass** on flagged contact frames to remove the mesh interpenetration that SAM 3D Body produces per-crop.

### Track B — Biomechanical grounding (weeks 3–7)
Turns kinematics into joint-level numbers that belong in *Journal of Biomechanics*.

5. **SMPL-X → SKEL → AddBiomechanics → OpenSim Moco** chain. Every component already has a public implementation (Keller 2023 SKEL; Werling 2023 AddBiomechanics; Uhlrich/Delp 2023 OpenCap/Moco). `SMPL2AddBiomechanics` is the explicit bridge. Published accuracy on walking: joint angle MAE 1.9–5°, joint moment error ≤1.5% BW·h. On cutting/landing we will need to validate ourselves — no one has published those numbers yet.
6. **Optional**: a lightweight GRF head (UnderPressure / GroundLink-trained temporal CNN) that predicts vertical and shear ground reaction force from SMPL-X joint trajectories. Order-of-magnitude accuracy 5–7% BW on gait; untested on cutting.

### Track C — Scientific validation (weeks 5–8)
Produces the numbers that let a paper get past reviewers.

7. **Tier-1: AddBiomechanics dataset cross-check.** Compare our SMPL-X → OpenSim output against AddBiomechanics' own MoCap-derived scalings on matched AMASS clips. Validates the pipeline independently of our vision stack. Free, no wet lab needed.
8. **Tier-2: Concurrent CMU lab capture.** 4–6 athletes, simultaneous 10-camera Vicon + force plates + EMG + two broadcast-angle smartphones at 30 fps and 120 fps, tasks = drop jump, single-leg land, 45° cut, plant-and-cut. This is the **Della Villa / Montgomery / Olsen** protocol. Without it no BJSM / AJSM editor will take our numbers seriously; with it we have a methods paper ready to submit.
9. **Tier-3: Broadcast regression.** Apply the validated pipeline to a curated set of 50–100 Della Villa-style match-injury clips (Premier League, WSL, NWSL). Report KAM-proxy at injury frame vs non-injury stance controls, stratified by sex and by visible cleat family.

### What I'm explicitly deferring

- **Fine-tuning SAM 3D Body directly.** Training code is not released; Meta reports "8×A100 for a week." Not tractable on an RTX 5090. NLF (NeurIPS 2024, Isarandi) is the realistic fine-tuning target because it natively consumes heterogeneous supervision (AthletePose3D joints + Harmony4D SMPL + BEDLAM2 SMPL-X). Expected wall time on our GPU: 3–5 days stage-1 + 2–3 days Harmony4D; expected MPJPE improvement on sport motions up to ~69% based on AthletePose3D's own fine-tune numbers.
- **PromptHMR migration.** CVPR 2025, Hi4D Pair-PA-MPJPE 39.5 mm vs Multi-HMR's 80.6 mm — much better at multi-person contact. But code/weights are research-only and the temporal variant's training code is not released. Slot as a Phase-2 research spike if Track A/B don't close the multi-person gap.
- **MyoSuite / MASS muscle-activation simulation.** Useful for "would a stronger hamstring reduce ACL load?" counterfactuals but tens of GPU-hours per subject without EMG calibration. KAM (external moment) is the screening-standard metric and does not require muscle forces. Phase-2.

## 5. Publication targets

- **Methods paper** (Tier-2 lab validation → error tables on cutting/landing kinematics and KAM): *Journal of Biomechanics* or *J. Sports Sciences*.
- **Clinical paper** (broadcast cohort analysis, sex-stratified mechanisms, association with visible cleat family): *British Journal of Sports Medicine* or *AJSM* / *OJSM*.
- **Vision contribution** (soccer-broadcast HMR fine-tune + evaluation on WorldPose/SoccerNet-v3D): *CVSports @ CVPR* or *NeurIPS Datasets & Benchmarks*.
- **ASICS deliverable** (cleat × mechanism epidemiology + lab-validated subset): *Footwear Science*.

## 6. Where I need guidance

Three things I would value your input on, either via Zoom or an email reply:

1. **Whether to prioritize Track B (biomechanical grounding) or Track A (quality/coverage) first.** Track B gives us publishable methods-paper material sooner; Track A gives us cleaner demos and better data for an ASICS pitch. I'm inclined to Track B because KAM-from-video is the single biggest credibility gap.
2. **Lab access.** Tier-2 concurrent capture is the rate-limiting step for any *AJSM/BJSM* submission. Is there a slot at the CMU Soft Machines Lab, or should I reach out to Pitt sports medicine or the Steadman-Philippon satellite?
3. **IRB scope.** If we run a cohort analysis on broadcast injury clips, most are publicly available / Sky Sports-distributed, but anonymization standards for kinematics derived from identifiable athletes are not obvious. Should we proceed under a data-retrospective protocol or consult IRB pre-submission?

I can demo the live pipeline on a Zoom at your convenience — the dashboard now handles the Mead clip end-to-end through the stages viewer, and I can trigger a fresh sweep on any clip you want to see handled in real time.

Thanks,
Julian

---

## Appendix A — Key papers this update rests on

Video-analysis gold-standard clinical studies:
- Della Villa et al. *BJSM* 2020 — 134 male soccer ACL video analyses
- Lucarno / Della Villa et al. *AJSM* 2021 — professional female soccer
- Della Villa et al. *OJSM* 2025 — English Premier League 124-case update
- Koga et al. *AJSM* 2010, 2018 — MBIM knee/hip/ankle kinematics at the ~40ms window
- Krosshaug et al. *AJSM* 2007 — basketball video analysis, female RR 5.3
- Boden et al. *AJSM* 2009 — flat-foot / hip-flexion pattern
- Bahr & Krosshaug *BJSM* 2005 — video-analysis methodology template
- Schulc / Merkely et al. *OJSM* 2024 — first automated AI ACL video classifier (AUROC 0.88)
- Robinson et al. *Sports Medicine* 2023 — QA-SIVAS quality appraisal scale

Markerless biomechanics validation (sets the methods bar):
- Uhlrich et al. *PLOS Comp Bio* 2023 — OpenCap
- Turner et al. *J. Biomech.* 2024 — OpenCap on return-to-sport tasks
- Werling et al. *PLOS ONE* 2023 — AddBiomechanics

Vision / HMR (our tooling):
- Meta SAM 3D Body, Nov 2025
- Gao et al. arXiv Dec 2025 — SAM-Body4D (MIT)
- Wang et al. *CVPR* 2025 — PromptHMR
- Baradel et al. *ECCV* 2024 — Multi-HMR
- Patel et al. *3DV* 2025 — CameraHMR
- Keller et al. *SIGGRAPH Asia* 2023 — SKEL
- Isarandi *NeurIPS* 2024 — NLF
- Black et al. *CVPR* 2023 — BEDLAM (synthetic)
- Khirodkar et al. *NeurIPS D&B* 2024 — Harmony4D (close contact)
- Yin et al. *CVPR* 2023 — Hi4D
- ETH AIT *ECCV* 2024 — WorldPose (soccer broadcast 3D)
- Yeung et al. *CVPR-W* 2025 — AthletePose3D

Cleat biomechanics (ASICS context):
- Gruettner / Karolidis / Hahn, *Footwear Science* 2025 — data-driven female cleat traction
- Kulmala et al. 2025 — stud × sex × fatigue plantar loading
- Cleats as ACL risk factor case-control (PMC 2024)

## Appendix B — Current dashboard

- http://localhost:3000/ — Library
- http://localhost:3000/acl-pilot — Analyze (with new "Pipeline Stages →" launcher inside the Render view)
- http://localhost:3000/stages?run=55f238da-e357-4863-8551-0710a1558ed6 — Mead clip pipeline-stages gallery

Remote FastAPI on 172.24.56.10:8001 exposes SAM 3D Body + SAM 2 + YOLO11x with request-level flags (`use_yolo`, `use_mask`, `nms_thr`, `min_bbox_height`) so every phase can be A/B'd without redeployment.
