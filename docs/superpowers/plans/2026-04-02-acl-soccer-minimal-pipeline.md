# ACL Soccer Minimal Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a research-grade, concise update from 3-5 curated soccer ACL clips using literature-style context review, short dense SAM 3D Body windows, stable single-athlete tracking, shared Athlense biomechanics metrics, and explicit success/failure notes.

**Architecture:** Replace the current whole-clip scan with a curated two-stage workflow. Each clip gets a longer human-reviewed context segment for situational coding plus a short dense `10-30` frame analysis window around the candidate `IC -> IF` period, one manually seeded athlete, IoU-based box propagation, SAM3D inference only on that athlete, and a compact output bundle: annotated stills, one summary table, and one short memo. To avoid ambiguous imports on the CMU box, run the pilot from a small isolated remote bundle that imports `sam_3d_body` from the existing `~/Code/sam-3d-body/` checkout and ships only the needed Athlense utilities for biomechanics and risk detection.

**Tech Stack:** Python 3.11, SAM 3D Body, ViTDet detector, OpenCV, `backend/services/biomechanics.py`, `backend/services/risk_detector.py`, remote RTX 5090.

---

## Scope And Constraints

- Do **not** scan full clips at low FPS.
- Do **not** create a second custom ACL-threshold stack when shared Athlense utilities already exist.
- Do **not** modify or delete existing remote GPU files, checkpoints, or shared setup.
- Run this workflow **directly on the CMU GPU box** from the `sam-3d-body` checkout; do **not** route through backend fallback paths for this pilot.
- Do **not** use `backend/services/sam3d_service.py` for this pilot because its remote/local/mock fallback behavior is too permissive for a research run.
- Run **one remote job at a time** and fail fast if remote inference is unavailable.
- Keep generated artifacts under `tmp/acl_soccer_minimal/` so the repo does not collect output noise.
- Treat all results as **research/prototype evidence**, not clinical claims.
- Phrase conclusions as **pattern-consistent with published ACL video-analysis literature**, not diagnosis or causal proof.

## File Structure

**Create**
- `sam-3d-body/acl_soccer_minimal_pipeline.py`
- `sam-3d-body/acl_soccer_manifest.example.json`
- `sam-3d-body/acl_soccer_manifest.local.json`
- `sam-3d-body/acl_soccer_review.local.json`
- `sam-3d-body/remote_pilot_bundle/`
- `docs/superpowers/plans/2026-04-02-acl-soccer-minimal-pipeline.md`

**Modify**
- None initially. Prefer adding a new script over changing shared demo scripts.

**Reuse Without Forking Logic**
- `sam-3d-body/demo.py`
- `sam-3d-body/notebook/utils.py`
- `sam-3d-body/sam_3d_body/sam_3d_body_estimator.py`
- `sam-3d-body/tools/build_detector.py`
- `sam-3d-body/tools/vis_utils.py`
- `backend/services/biomechanics.py`
- `backend/services/risk_detector.py`
- `backend/services/tracker_service.py` (threshold guidance only)
- `docs/PROJECT_STATUS.md`
- `CLAUDE.md`

**Output Artifacts**
- `tmp/acl_soccer_minimal/<clip>/candidate_frame.jpg`
- `tmp/acl_soccer_minimal/<clip>/contact_window_strip.jpg`
- `tmp/acl_soccer_minimal/summary.csv`
- `tmp/acl_soccer_minimal/professor_update.md`

---

### Task 0: Curate The Actual Run Inputs

**Files:**
- Create: `sam-3d-body/acl_soccer_manifest.local.json`
- Create: `sam-3d-body/acl_soccer_review.local.json`
- Test: `python -m json.tool sam-3d-body/acl_soccer_manifest.local.json`
- Test: `python -m json.tool sam-3d-body/acl_soccer_review.local.json`

- [ ] **Step 1: Create the real execution manifest**

The pilot is not complete with only the example schema. Create the actual run manifest over the exact normalized clip files that will be analyzed on the CMU GPU.

- [ ] **Step 2: Start with exactly 3 windows**

Required scenario coverage:
- one clean `1v1` or isolated player window
- one crowded or occluded window
- one explicit risk case such as camera cut, replay jump, codec-normalized clip, or partial limb visibility

Expand to 4-5 only if one comparison bucket is still missing.

- [ ] **Step 3: Annotate on the final playable file**

All `start_frame`, `end_frame`, and `initial_bbox` annotations must be created on the exact H.264-normalized file that the runner will read, not on an earlier source download.

- [ ] **Step 4: Add minimal reviewer metadata**

Each curated window should have two human annotations recorded before inference:
- primary reviewer labels the window
- second reviewer verifies `injured_side`, `view_type`, and `phase_anchor`

Use consensus only after both first-pass labels exist.

- [ ] **Step 5: Store reviewer decisions in a concrete sidecar artifact**

Create `acl_soccer_review.local.json` with one entry per clip:

```json
[
  {
    "name": "rodrygo_getafe",
    "primary_reviewer": "initials_1",
    "secondary_reviewer": "initials_2",
    "seed_confirms_target_athlete": true,
    "identity_checks": {
      "seed_frame": true,
      "mid_frame": true,
      "last_frame": true,
      "post_overlap_checks": []
    },
    "view_consensus": "live",
    "phase_consensus": "IC_to_IF",
    "usable_for_metrics": true,
    "notes": "clean 1v1, right leg plant visible"
  }
]
```

This artifact is required evidence for any clip labeled `usable` or `limited`.

**Acceptance criteria**
- The execution artifact exists, not just the example manifest.
- The first 3 clips already cover best-case and failure-case comparison.
- Every annotation references the final normalized media file.

---

### Task 1: Lock The Minimal Research Contract

**Files:**
- Create: `sam-3d-body/acl_soccer_manifest.example.json`
- Test: `python -m json.tool sam-3d-body/acl_soccer_manifest.example.json`

- [ ] **Step 1: Define the manifest schema**

Use one entry per curated clip window:

```json
[
  {
    "name": "rodrygo_getafe",
    "video_path": "/home/cmumbl/Code/sam-3d-body/acl_soccer_clips/rodrygo_injury_raw_h264.mp4",
    "context_start_frame": 0,
    "context_end_frame": 450,
    "seed_frame": 120,
    "start_frame": 120,
    "end_frame": 145,
    "injured_side": "right",
    "view_type": "live",
    "phase_anchor": "IC_to_IF",
    "initial_bbox": [930, 230, 1260, 930],
    "scenario_tag": "pressing_tackling_clear_1v1",
    "expected_outcome": "usable",
    "failure_risk": "identity drift if tackler overlaps",
    "notes": "pressing/cutting moment, right leg plant"
  }
]
```

- [ ] **Step 2: Keep windows short and explicit**

Rules:
- `context_start_frame:context_end_frame` is for human situational review only.
- `seed_frame` is mandatory and `initial_bbox` is defined on `seed_frame`, not implicitly on some other frame.
- `end_frame - start_frame` must stay within `10-30` frames unless there is a documented reason.
- `initial_bbox` is mandatory and must identify one athlete only.
- `injured_side`, `view_type`, and `phase_anchor` are mandatory.
- `scenario_tag`, `expected_outcome`, and `failure_risk` are mandatory.
- `notes` must say why the window matters: `clear`, `occluded`, `1v1`, `collision`, `camera cut`, etc.
- `expected_outcome` must be one of `usable`, `limited`, or `poor`.
- `view_type` must be one of `live`, `replay`, or `unclear`.
- Numeric cross-clip comparison should prefer `live` windows; `replay` windows require an explicit memo note.
- The dense `start_frame:end_frame` window must not cross a `live/replay` boundary. If it does, split the clip or mark it `poor`.

- [ ] **Step 3: Verify the manifest shape**

Run:

```bash
python -m json.tool sam-3d-body/acl_soccer_manifest.example.json
```

Expected: valid formatted JSON with no parse errors.

**Acceptance criteria**
- Every clip has a short window.
- Every clip has one explicit athlete seed.
- Every clip has an explicit context window for manual situational coding.
- Every clip records `injured_side`, `view_type`, and `phase_anchor`.
- Every clip binds `initial_bbox` to a specific `seed_frame`.
- Every clip has a matching reviewer sidecar entry before inference runs.
- The manifest itself is enough to rerun the analysis deterministically.

---

### Task 2: Build A Short-Window Single-Athlete Runner

**Files:**
- Create: `sam-3d-body/acl_soccer_minimal_pipeline.py`
- Create: `sam-3d-body/remote_pilot_bundle/`
- Reuse: `sam-3d-body/demo.py`
- Reuse: `sam-3d-body/notebook/utils.py`
- Reuse: `sam-3d-body/tools/build_detector.py`

- [ ] **Step 1: Load SAM3D once and keep the runner narrow**

The new script should:
- load the manifest
- load the SAM3D estimator once
- run on the CMU GPU box from a small isolated pilot directory such as `~/Code/athlense-acl-pilot/`
- import `sam_3d_body` from the existing `~/Code/sam-3d-body/` checkout via explicit `PYTHONPATH`
- copy only the needed shared Athlense utilities into the pilot bundle:
  - `backend/services/biomechanics.py`
  - `backend/services/risk_detector.py`
- import these copied files directly inside the pilot bundle as local modules, e.g. `import biomechanics` and `import risk_detector`
- process only `start_frame:end_frame`
- write outputs only into `tmp/acl_soccer_minimal/`
- stop immediately if the remote environment is unavailable

- [ ] **Step 2: Seed one athlete in frame 1**

Implementation contract:
- use `initial_bbox` directly on `seed_frame` for every clip
- do **not** auto-choose a first athlete when the manifest is incomplete
- fail fast if `initial_bbox` is missing

- [ ] **Step 3: Add remote preflight and runtime proof**

Before any clip runs:
- verify remote host and user
- verify CUDA is available
- log GPU model and active device
- abort if any core component runs on CPU
- abort if the script path or imports route through `backend/services/sam3d_service.py`

- [ ] **Step 4: Propagate the same athlete with IoU tracking**

Minimal helpers:

```python
def box_iou(a, b) -> float: ...
def track_box(prev_box, boxes, min_iou=0.5): ...
def expand_box(box, width, height, scale=1.1): ...
```

Behavior:
- run detector only to refresh candidate boxes
- keep the athlete identity by highest IoU with the previous box
- if no box matches, mark the frame as lost rather than switching athletes
- require manual identity confirmation at first, middle, and last frame before a clip can be labeled `usable` or `limited`
- after any overlap, cut, or ambiguous re-detection event, require one extra manual identity confirmation on the first frame after that event

- [ ] **Step 5: Run SAM3D only on the tracked box**

Call pattern:

```python
outputs = estimator.process_one_image(frame_rgb, bboxes=tracked_box.reshape(1, 4))
```

Expected result: one athlete output per frame, or an explicit miss.

- [ ] **Step 6: Reject broad-scan behavior**

The new script must **not** include:
- whole-clip `sample_fps` scanning
- `max_frames=300/400` style broad sweeps
- selecting `outputs[0]` from multi-person full-frame detection
- full annotated MP4 generation by default

**Acceptance criteria**
- One clip window can be processed without touching frames outside the window.
- The athlete identity is stable or explicitly marked as lost.
- The script never silently jumps to another player.
- The script does not fall back to local CPU or mock outputs for this pilot.
- The remote bundle is isolated and does not modify the existing CMU `sam-3d-body` checkout.

---

### Task 3: Reuse Shared Biomechanics And Emit Only Minimal Outputs

**Files:**
- Create: `sam-3d-body/acl_soccer_minimal_pipeline.py`
- Reuse: `backend/services/biomechanics.py`
- Reuse: `backend/services/risk_detector.py`

- [ ] **Step 1: Compute shared Athlense metrics from `pred_joint_coords`**

Call pattern:

```python
metrics = compute_joint_angles(output["pred_joint_coords"])
```

Required metrics for the professor update:
- `knee_valgus_l`, `knee_valgus_r`
- `knee_flexion_l`, `knee_flexion_r`
- `hip_flexion_l`, `hip_flexion_r`
- `trunk_lateral_flexion`

Reject a frame from candidate ranking if:
- joint arrays are malformed
- metrics are all-zero because of fallback
- values are NaN/inf
- the peak event is a one-frame spike unsupported by adjacent frames

These validity gates must run **before** any call to `detect_risks()`. If a frame fails them, exclude it from the timeline. If the window loses too many frames to these gates, label the clip `poor` and skip risk detection entirely.

- [ ] **Step 2: Build a window timeline compatible with `detect_risks()`**

Minimal frame record:

```python
{
    "frame_seq": frame_idx,
    "timestamp_s": frame_idx / fps,
    **metrics,
}
```

- [ ] **Step 3: Use shared risk rules**

Call:

```python
events = detect_risks(timeline, person_id=0)
```

Do **not** add a second custom threshold stack unless there is a documented research reason.

- [ ] **Step 4: Pick one candidate frame**

Selection order:
1. frame with strongest shared risk events
2. otherwise frame with highest valgus + lowest flexion within the window
3. reject the frame if the mesh fit is visibly implausible or identity is uncertain
4. reject the frame if adjacent frames do not support the same qualitative pattern

- [ ] **Step 5: Emit concise outputs only**

Required outputs per clip:
- one candidate-frame still with mesh overlay + short caption
- one strip of 3-5 frames across the dense window
- one CSV row:

```csv
clip,scenario_tag,window_frames,fit_quality,failure_reason,candidate_frame,peak_knee_valgus,min_knee_flexion,risk_events,takeaway
```

Required memo shape:
- `what clip`
- `what window`
- `fit usable or not`
- `candidate frame`
- `one-sentence takeaway`

Reporting rules:
- round or bin angles to coarse `5°` resolution in the memo
- only include numeric angle summaries for `usable` clips
- `limited` clips may still contribute mechanism or situational notes
- treat `replay`-derived metrics as a lower evidence class unless explicitly justified
- keep the memo short: maximum 4 bullets total, with no per-frame numeric dump outside the selected candidate frame summary

**Acceptance criteria**
- Outputs are concise enough to paste into a professor update.
- All biomechanical numbers come from shared repo utilities.
- Each clip has an explicit fit-quality label: `usable`, `limited`, or `poor`.
- Candidate-frame rendering happens **after** frame selection; metrics first, rendering second.

---

### Task 4: Add Failure Gates Before Scaling To All 3-5 Clips

**Files:**
- Create: `sam-3d-body/acl_soccer_minimal_pipeline.py`
- Output: `tmp/acl_soccer_minimal/professor_update.md`

- [ ] **Step 1: Encode failure cases as required checks**

The pipeline must explicitly record these failure modes:
- identity switch risk
- no detection in seed frame
- no matching box in later frame
- heavy occlusion or crowd overlap
- camera cut inside the window
- unusable mesh fit despite a stable box
- codec/decode issue
- replay/zoom jump inside the chosen window
- plausible-looking numbers from a visibly bad mesh
- numerically extreme one-frame spikes unsupported by adjacent frames

- [ ] **Step 2: Fail small before running all clips**

Run first on two representative windows:
- one relatively clean `1v1` or isolated player window
- one crowded or partially occluded window

Expected outcome:
- at least one `usable` example
- at least one documented failure or limitation

- [ ] **Step 3: Only expand after a review gate**

Review questions:
- Are we following the same athlete across the whole window?
- Are we using shared biomechanics/risk utilities only?
- Are the outputs brief enough for a CMU professor update?
- Are we documenting failures instead of hiding them?
- Did we keep the literature-style distinction between context review and dense compute window?
- Did we avoid generating heavy debug artifacts that are not needed for the memo?
- Did we keep live and replay evidence classes clearly separated?

- [ ] **Step 4: Write the professor-facing summary**

Target structure:

```md
## ACL Soccer SAM3D Pilot
- Analyzed 3-5 short windows from curated soccer ACL-related clips.
- Best case: [clip] was usable; candidate frame showed [metric summary].
- Failure case: [clip] broke under [occlusion/camera cut/identity drift].
- Current takeaway: SAM3D is promising for short, curated windows but not yet reliable for broad automatic screening.
```

**Acceptance criteria**
- The first deliverable is a memo, not a debug dump.
- Failure modes are part of the result, not hidden in logs.
- The workflow is safe to run on the shared remote GPU.

---

## Review Loop

Run this plan through two reviewer passes before implementation:

1. **Architecture / minimality review**
- challenge any step that goes beyond the documented project goal
- reject broad scans, duplicate metrics stacks, and debug-heavy artifacts

2. **Failure-case review**
- generate concrete break cases:
  - wrong athlete selected in frame 1
  - detector returns multiple overlapping players
  - athlete leaves frame
  - broadcast replay changes zoom or angle
  - mesh fit is stable visually but biomechanics are implausible

If either review finds a gap, update this plan before touching pipeline code.

## Verification Checklist

- [ ] Remote GPU is only used for short curated windows.
- [ ] Remote GPU health was checked immediately before the pilot run.
- [ ] Outputs are written to `tmp/acl_soccer_minimal/`.
- [ ] No existing remote files or checkpoints are modified.
- [ ] No local CPU or mock fallback path was used.
- [ ] Remote logs prove the model, detector, and FOV estimator ran on CUDA.
- [ ] Same athlete was manually confirmed at first, middle, and last frame of every non-poor clip.
- [ ] Same athlete was re-confirmed after any overlap or ambiguous redetection event.
- [ ] At least one clean success case and one clear failure case are documented.
- [ ] Final memo is short enough to send directly to a professor.

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-04-02-acl-soccer-minimal-pipeline.md`.

Two execution options:

1. **Subagent-Driven (recommended)** — implement task-by-task with a fresh reviewer pass between tasks.
2. **Inline Execution** — implement in this session with explicit checkpoints after each task.
