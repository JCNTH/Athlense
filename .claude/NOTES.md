# Claude Code — Active Context

Short pointer file so this workspace's Claude session lands on the right docs.

## Read first
- [../CLAUDE.md](../CLAUDE.md) — project overview
- [../docs/PERSON_PERSON_PROBLEM.md](../docs/PERSON_PERSON_PROBLEM.md) — CURRENT PAIN POINT (tackles drop one player + messed-up 3D)
- [../docs/MASK_CONDITIONING_AND_PLAN.md](../docs/MASK_CONDITIONING_AND_PLAN.md) — mask viability + revised implementation plan

## Active work
Fixing person-person contact reconstruction. Priority order:
1. MHR70 ↔ SMPL-X joint-index mismatch in `biomechanics.py` (½ day)
2. External YOLO11x detector with permissive NMS before SAM 3D (2-3 days) — main fix
3. SAM2 mask conditioning (2 days) — refinement, not recall fix
4. BoT-SORT tracker swap via `boxmot` (3 days)
5. Interaction-detector smoothing + closing-speed clamp ≤10 m/s (1 day)

## Remote GPU facts (as of 2026-04-16)
- Persistent FastAPI at `172.24.56.10:8001`; model warm in ~8 GB VRAM.
- Conda env `sam_3d_body` at `/home/cmumbl/Software/anaconda3/envs/sam_3d_body/`.
- Disk 96% full (156 GB free). Clean before any new checkpoint download.
- SAM2 / SAM3 NOT installed yet.
- Server bound `0.0.0.0:8001` with CORS `*` and no auth — known exposure issue.

## Feature flags in play
`USE_EXTERNAL_DETECTOR`, `USE_SAM2_MASKS`, `USE_BOTSORT`.
