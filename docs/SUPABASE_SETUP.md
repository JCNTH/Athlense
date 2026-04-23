# Athlense — Supabase Setup Guide

## Project Info

- **Supabase URL:** `https://mfgimtqqdjvdsmtdzwye.supabase.co`
- **Dashboard:** `https://supabase.com/dashboard/project/mfgimtqqdjvdsmtdzwye`

---

## 1. Storage Buckets

Create these buckets in Supabase Dashboard → Storage:

### `videos`
- **Public:** No
- **File size limit:** 500 MB
- **Allowed MIME types:** `video/mp4, video/quicktime, video/x-msvideo, video/webm`
- **Structure:**
  ```
  videos/
    {clip_id}/{filename}.mp4
  ```

### `frames`
- **Public:** No
- **File size limit:** 5 MB
- **Allowed MIME types:** `image/jpeg, image/png`
- **Structure:**
  ```
  frames/
    {clip_id}/{extraction_id}/{seq:04d}.jpg
  ```

### `meshes`
- **Public:** No
- **File size limit:** 50 MB
- **Allowed MIME types:** `application/json, image/jpeg, image/png, application/octet-stream`
- **Structure:**
  ```
  meshes/
    {clip_id}/{inference_run_id}/
      person_{person_id}/
        mesh_data.json          # vertices + faces + SMPL-X params
        overlay.jpg             # mesh rendered on frame
        mesh_front.jpg          # standalone front view
        mesh_side.jpg           # standalone side view
  ```

---

## 2. Database Tables

Run these SQL migrations in Supabase Dashboard → SQL Editor, in order.

### Migration 001: Core Tables

```sql
-- ============================================================
-- CLIPS — Video metadata
-- ============================================================
CREATE TABLE clips (
  id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
  clip_id TEXT UNIQUE NOT NULL,
  filename TEXT NOT NULL,
  original_url TEXT,                    -- YouTube URL if ingested
  sport TEXT DEFAULT 'unknown',        -- soccer, basketball, running, other
  recording_fps REAL,
  clip_duration_s REAL,
  resolution_w INTEGER,
  resolution_h INTEGER,
  frame_count INTEGER,
  file_size_bytes BIGINT,
  storage_path TEXT,                   -- path in videos bucket

  -- Metadata
  description TEXT,
  tags TEXT[] DEFAULT '{}',
  source TEXT,                         -- youtube, upload, url

  created_at TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX idx_clips_sport ON clips(sport);
CREATE INDEX idx_clips_created ON clips(created_at DESC);

-- ============================================================
-- FRAME_EXTRACTIONS — Frame sampling jobs
-- ============================================================
CREATE TABLE frame_extractions (
  id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
  clip_id TEXT NOT NULL REFERENCES clips(clip_id) ON DELETE CASCADE,

  strategy TEXT NOT NULL,              -- all, uniform_fps, uniform_count
  frames_requested INTEGER,           -- num frames requested
  frames_extracted INTEGER,            -- num frames actually extracted
  fps_target REAL,                     -- target FPS for uniform_fps
  start_s REAL DEFAULT 0,             -- trim start
  end_s REAL,                          -- trim end

  storage_prefix TEXT,                 -- frames/{clip_id}/{extraction_id}/

  created_at TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX idx_extractions_clip ON frame_extractions(clip_id);

-- ============================================================
-- EXTRACTED_FRAMES — Individual frame metadata
-- ============================================================
CREATE TABLE extracted_frames (
  id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
  extraction_id UUID NOT NULL REFERENCES frame_extractions(id) ON DELETE CASCADE,
  clip_id TEXT NOT NULL,

  seq INTEGER NOT NULL,                -- 0-indexed sequence number
  global_index INTEGER,                -- index in original video
  timestamp_s REAL NOT NULL,           -- timestamp in seconds
  storage_path TEXT NOT NULL,          -- path in frames bucket
  width INTEGER,
  height INTEGER,

  created_at TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX idx_frames_extraction ON extracted_frames(extraction_id);
CREATE INDEX idx_frames_seq ON extracted_frames(extraction_id, seq);

-- ============================================================
-- INFERENCE_RUNS — SAM 3D Body inference jobs
-- ============================================================
CREATE TABLE inference_runs (
  id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
  clip_id TEXT NOT NULL REFERENCES clips(clip_id) ON DELETE CASCADE,
  extraction_id UUID REFERENCES frame_extractions(id),

  model_name TEXT NOT NULL DEFAULT 'sam3d-body',  -- sam3d-body, sam-body4d, multi-hmr
  model_variant TEXT DEFAULT 'dinov3',             -- dinov3, vith
  detector_name TEXT DEFAULT 'vitdet',
  tracker_name TEXT,                               -- bot-sort, byte-track

  -- Config
  confidence_threshold REAL DEFAULT 0.5,
  max_persons INTEGER DEFAULT 12,

  -- Results summary
  persons_detected INTEGER,
  frames_processed INTEGER,
  inference_device TEXT,               -- cpu, cuda, mps
  total_latency_ms REAL,

  status TEXT DEFAULT 'pending',       -- pending, running, done, error
  error_message TEXT,

  created_at TIMESTAMPTZ DEFAULT now(),
  completed_at TIMESTAMPTZ
);

CREATE INDEX idx_inference_clip ON inference_runs(clip_id);
CREATE INDEX idx_inference_status ON inference_runs(status);

-- ============================================================
-- TRACKED_PERSONS — Per-person tracking identity
-- ============================================================
CREATE TABLE tracked_persons (
  id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
  inference_run_id UUID NOT NULL REFERENCES inference_runs(id) ON DELETE CASCADE,
  clip_id TEXT NOT NULL,

  person_id INTEGER NOT NULL,          -- tracker-assigned ID (0, 1, 2...)
  label TEXT,                          -- user-assigned label (e.g., "Player #7")
  team TEXT,                           -- home, away, referee, unknown
  color TEXT,                          -- hex color for UI display

  -- Tracking stats
  first_frame INTEGER,
  last_frame INTEGER,
  total_frames INTEGER,
  avg_confidence REAL,
  avg_bbox_area REAL,

  created_at TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX idx_persons_run ON tracked_persons(inference_run_id);

-- ============================================================
-- MESH_FRAMES — Per-person, per-frame 3D mesh data
-- ============================================================
CREATE TABLE mesh_frames (
  id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
  inference_run_id UUID NOT NULL REFERENCES inference_runs(id) ON DELETE CASCADE,
  person_id INTEGER NOT NULL,
  frame_seq INTEGER NOT NULL,          -- frame sequence number

  -- Bounding box
  bbox_x1 REAL, bbox_y1 REAL, bbox_x2 REAL, bbox_y2 REAL,
  detection_confidence REAL,

  -- Camera params
  focal_length REAL,
  cam_t REAL[] NOT NULL,               -- [tx, ty, tz] camera translation

  -- SMPL-X params (stored as arrays for efficiency)
  vertices_path TEXT,                  -- path to mesh JSON in storage (for full vertex data)

  -- Key joint positions (3D, camera space) — stored directly for fast queries
  -- Format: [x, y, z] per joint
  joint_positions JSONB,               -- all SMPL-X joints

  -- Precomputed angles (degrees) for fast biomechanics queries
  knee_valgus_l REAL,
  knee_valgus_r REAL,
  knee_flexion_l REAL,
  knee_flexion_r REAL,
  hip_abduction_l REAL,
  hip_abduction_r REAL,
  hip_flexion_l REAL,
  hip_flexion_r REAL,
  ankle_dorsiflexion_l REAL,
  ankle_dorsiflexion_r REAL,
  trunk_lateral_flexion REAL,
  trunk_forward_flexion REAL,

  created_at TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX idx_mesh_frames_run ON mesh_frames(inference_run_id);
CREATE INDEX idx_mesh_frames_person ON mesh_frames(inference_run_id, person_id);
CREATE INDEX idx_mesh_frames_seq ON mesh_frames(inference_run_id, person_id, frame_seq);

-- ============================================================
-- RISK_EVENTS — Flagged ACL injury risk moments
-- ============================================================
CREATE TABLE risk_events (
  id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
  inference_run_id UUID NOT NULL REFERENCES inference_runs(id) ON DELETE CASCADE,
  person_id INTEGER NOT NULL,
  frame_seq INTEGER NOT NULL,

  event_type TEXT NOT NULL,            -- valgus_spike, low_flexion, flat_foot, trunk_shift
  severity TEXT NOT NULL,              -- high, medium, low
  description TEXT,

  -- The metric that triggered this event
  metric_name TEXT,                    -- e.g., knee_valgus_l
  metric_value REAL,                   -- e.g., 14.2
  threshold REAL,                      -- e.g., 12.0

  created_at TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX idx_risk_events_run ON risk_events(inference_run_id);
CREATE INDEX idx_risk_events_person ON risk_events(inference_run_id, person_id);
CREATE INDEX idx_risk_events_severity ON risk_events(severity);

-- ============================================================
-- ANALYSIS_INSIGHTS — AI-generated natural language analysis
-- ============================================================
CREATE TABLE analysis_insights (
  id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
  inference_run_id UUID NOT NULL REFERENCES inference_runs(id) ON DELETE CASCADE,
  clip_id TEXT NOT NULL,

  -- Which person(s) this insight covers
  person_ids INTEGER[] DEFAULT '{}',   -- empty = all persons in run

  -- AI model used
  model_name TEXT NOT NULL DEFAULT 'claude-sonnet-4-6',
  prompt_version TEXT DEFAULT 'v1',

  -- Structured insight sections
  movement_summary TEXT,               -- Overall movement analysis
  risk_assessment TEXT,                 -- ACL injury risk narrative
  risk_level TEXT,                      -- high, medium, low, none
  key_moments JSONB DEFAULT '[]',      -- [{frame, description, severity}]
  shoe_interaction_notes TEXT,          -- Cleat/surface analysis (ASICS-specific)
  training_recommendations TEXT,       -- Neuromuscular training suggestions
  comparative_notes TEXT,              -- How this compares to other runs/athletes

  -- Raw response
  raw_response JSONB,                  -- Full Claude response
  input_tokens INTEGER,
  output_tokens INTEGER,
  latency_ms REAL,

  created_at TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX idx_insights_run ON analysis_insights(inference_run_id);
CREATE INDEX idx_insights_risk ON analysis_insights(risk_level);

-- ============================================================
-- WORKSPACES — Saved analysis sessions
-- ============================================================
CREATE TABLE workspaces (
  id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
  name TEXT UNIQUE NOT NULL,
  description TEXT,

  -- Saved UI state
  selected_clip_id TEXT,
  selected_inference_run_id UUID,
  selected_person_id INTEGER,
  ui_state JSONB DEFAULT '{}',         -- frame position, overlay toggles, etc.

  created_at TIMESTAMPTZ DEFAULT now(),
  updated_at TIMESTAMPTZ DEFAULT now()
);
```

### Migration 002: RLS Policies

```sql
-- Enable RLS on all tables
ALTER TABLE clips ENABLE ROW LEVEL SECURITY;
ALTER TABLE frame_extractions ENABLE ROW LEVEL SECURITY;
ALTER TABLE extracted_frames ENABLE ROW LEVEL SECURITY;
ALTER TABLE inference_runs ENABLE ROW LEVEL SECURITY;
ALTER TABLE tracked_persons ENABLE ROW LEVEL SECURITY;
ALTER TABLE mesh_frames ENABLE ROW LEVEL SECURITY;
ALTER TABLE risk_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE analysis_insights ENABLE ROW LEVEL SECURITY;
ALTER TABLE workspaces ENABLE ROW LEVEL SECURITY;

-- Service role has full access (backend uses service_role key)
CREATE POLICY "Service role full access" ON clips
  FOR ALL USING (auth.role() = 'service_role');
CREATE POLICY "Service role full access" ON frame_extractions
  FOR ALL USING (auth.role() = 'service_role');
CREATE POLICY "Service role full access" ON extracted_frames
  FOR ALL USING (auth.role() = 'service_role');
CREATE POLICY "Service role full access" ON inference_runs
  FOR ALL USING (auth.role() = 'service_role');
CREATE POLICY "Service role full access" ON tracked_persons
  FOR ALL USING (auth.role() = 'service_role');
CREATE POLICY "Service role full access" ON mesh_frames
  FOR ALL USING (auth.role() = 'service_role');
CREATE POLICY "Service role full access" ON risk_events
  FOR ALL USING (auth.role() = 'service_role');
CREATE POLICY "Service role full access" ON analysis_insights
  FOR ALL USING (auth.role() = 'service_role');
CREATE POLICY "Service role full access" ON workspaces
  FOR ALL USING (auth.role() = 'service_role');

-- Anon can read clips and results (for frontend)
CREATE POLICY "Anon read clips" ON clips
  FOR SELECT USING (true);
CREATE POLICY "Anon read extractions" ON frame_extractions
  FOR SELECT USING (true);
CREATE POLICY "Anon read frames" ON extracted_frames
  FOR SELECT USING (true);
CREATE POLICY "Anon read inference" ON inference_runs
  FOR SELECT USING (true);
CREATE POLICY "Anon read persons" ON tracked_persons
  FOR SELECT USING (true);
CREATE POLICY "Anon read meshes" ON mesh_frames
  FOR SELECT USING (true);
CREATE POLICY "Anon read risks" ON risk_events
  FOR SELECT USING (true);
CREATE POLICY "Anon read insights" ON analysis_insights
  FOR SELECT USING (true);
CREATE POLICY "Anon read workspaces" ON workspaces
  FOR SELECT USING (true);
```

### Migration 003: Storage Policies

```sql
-- Storage bucket policies (run in SQL editor)

-- Videos bucket: service role upload, anon read
INSERT INTO storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
VALUES (
  'videos', 'videos', false, 524288000,
  ARRAY['video/mp4', 'video/quicktime', 'video/x-msvideo', 'video/webm']
) ON CONFLICT (id) DO NOTHING;

-- Frames bucket
INSERT INTO storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
VALUES (
  'frames', 'frames', false, 5242880,
  ARRAY['image/jpeg', 'image/png']
) ON CONFLICT (id) DO NOTHING;

-- Meshes bucket
INSERT INTO storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
VALUES (
  'meshes', 'meshes', false, 52428800,
  ARRAY['application/json', 'image/jpeg', 'image/png', 'application/octet-stream']
) ON CONFLICT (id) DO NOTHING;

-- Storage policies
CREATE POLICY "Service role upload videos" ON storage.objects
  FOR INSERT WITH CHECK (bucket_id = 'videos' AND auth.role() = 'service_role');
CREATE POLICY "Service role upload frames" ON storage.objects
  FOR INSERT WITH CHECK (bucket_id = 'frames' AND auth.role() = 'service_role');
CREATE POLICY "Service role upload meshes" ON storage.objects
  FOR INSERT WITH CHECK (bucket_id = 'meshes' AND auth.role() = 'service_role');

CREATE POLICY "Anon read videos" ON storage.objects
  FOR SELECT USING (bucket_id = 'videos');
CREATE POLICY "Anon read frames" ON storage.objects
  FOR SELECT USING (bucket_id = 'frames');
CREATE POLICY "Anon read meshes" ON storage.objects
  FOR SELECT USING (bucket_id = 'meshes');

-- Service role can delete
CREATE POLICY "Service role delete videos" ON storage.objects
  FOR DELETE USING (bucket_id = 'videos' AND auth.role() = 'service_role');
CREATE POLICY "Service role delete frames" ON storage.objects
  FOR DELETE USING (bucket_id = 'frames' AND auth.role() = 'service_role');
CREATE POLICY "Service role delete meshes" ON storage.objects
  FOR DELETE USING (bucket_id = 'meshes' AND auth.role() = 'service_role');
```

---

## 3. Table Relationships

```
clips (1) ──── (N) frame_extractions
                      │
                      └── (N) extracted_frames

clips (1) ──── (N) inference_runs
                      │
                      ├── (N) tracked_persons
                      ├── (N) mesh_frames
                      ├── (N) risk_events
                      └── (N) analysis_insights

mesh_frames links to tracked_persons via (inference_run_id, person_id)
risk_events links to mesh_frames via (inference_run_id, person_id, frame_seq)
```

---

## 4. Key Queries

### Get all clips with run counts
```sql
SELECT c.*, COUNT(ir.id) as run_count
FROM clips c
LEFT JOIN inference_runs ir ON ir.clip_id = c.clip_id
GROUP BY c.id
ORDER BY c.created_at DESC;
```

### Get biomechanics timeline for a person
```sql
SELECT frame_seq, knee_valgus_l, knee_valgus_r, knee_flexion_l, knee_flexion_r,
       hip_abduction_l, trunk_lateral_flexion
FROM mesh_frames
WHERE inference_run_id = $1 AND person_id = $2
ORDER BY frame_seq;
```

### Get risk events for a run
```sql
SELECT re.*, tp.label, tp.team, tp.color
FROM risk_events re
JOIN tracked_persons tp ON tp.inference_run_id = re.inference_run_id
  AND tp.person_id = re.person_id
WHERE re.inference_run_id = $1
ORDER BY re.frame_seq;
```

### Get mesh data for 3D viewer (single frame)
```sql
SELECT mf.*, tp.label, tp.color
FROM mesh_frames mf
JOIN tracked_persons tp ON tp.inference_run_id = mf.inference_run_id
  AND tp.person_id = mf.person_id
WHERE mf.inference_run_id = $1 AND mf.frame_seq = $2;
```

---

## 5. Storage Path Conventions

| Data | Bucket | Path Pattern |
|------|--------|-------------|
| Video file | `videos` | `{clip_id}/{filename}.mp4` |
| Extracted frame | `frames` | `{clip_id}/{extraction_id}/{seq:04d}.jpg` |
| Mesh vertices JSON | `meshes` | `{clip_id}/{run_id}/person_{pid}/mesh_f{seq:04d}.json` |
| Overlay render | `meshes` | `{clip_id}/{run_id}/person_{pid}/overlay_f{seq:04d}.jpg` |

---

## 6. Setup Checklist

- [ ] Create Supabase project (already done: `mfgimtqqdjvdsmtdzwye`)
- [ ] Run Migration 001 (core tables) in SQL Editor
- [ ] Run Migration 002 (RLS policies) in SQL Editor
- [ ] Run Migration 003 (storage buckets + policies) in SQL Editor
- [ ] Verify buckets appear in Storage dashboard: `videos`, `frames`, `meshes`
- [ ] Test service_role key can insert into clips table
- [ ] Test anon key can read from clips table
- [ ] Set env vars in `backend/.env` and `athlense-app/.env.local`
