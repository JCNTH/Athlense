/**
 * Athlense API client — REST + SSE streaming helpers.
 * Backend runs on localhost:8000 (FastAPI).
 */

const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

// ── SSE Streaming ──────────────────────────────────────────

export interface SSEPayload {
  step: string;
  status: "active" | "done" | "error";
  detail: string;
  pct?: number;
  elapsed_s?: number;
  data?: Record<string, unknown>;
}

type SSECallback = (payload: SSEPayload) => void;

export function streamSSE(
  url: string,
  body: object | FormData,
  onEvent: SSECallback
): AbortController {
  const controller = new AbortController();
  const isForm = body instanceof FormData;

  fetch(`${API}${url}`, {
    method: "POST",
    headers: isForm ? {} : { "Content-Type": "application/json" },
    body: isForm ? body : JSON.stringify(body),
    signal: controller.signal,
  })
    .then(async (res) => {
      if (!res.ok) {
        onEvent({ step: "error", status: "error", detail: `HTTP ${res.status}` });
        return;
      }
      const reader = res.body!.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop()!;
        for (const line of lines) {
          if (line.startsWith("data: ")) {
            try {
              onEvent(JSON.parse(line.slice(6)));
            } catch (err) {
              console.warn("SSE JSON parse error:", err);
            }
          }
        }
      }
    })
    .catch((err) => {
      if (err.name !== "AbortError") {
        onEvent({ step: "error", status: "error", detail: err.message });
      }
    });

  return controller;
}

export function streamUpload(
  file: File,
  sport: string,
  onEvent: SSECallback
): AbortController {
  const form = new FormData();
  form.append("file", file);
  form.append("sport", sport);
  return streamSSE("/upload", form, onEvent);
}

// ── REST helpers ───────────────────────────────────────────

async function get<T>(path: string): Promise<T> {
  const res = await fetch(`${API}${path}`);
  if (!res.ok) throw new Error(`GET ${path}: ${res.status}`);
  return res.json();
}

async function del(path: string): Promise<void> {
  const res = await fetch(`${API}${path}`, { method: "DELETE" });
  if (!res.ok) throw new Error(`DELETE ${path}: ${res.status}`);
}

// Health
export const fetchHealth = () => get<{
  status: string; inference_mode: string; gpu_available: boolean; supabase: boolean;
}>("/health");

// Clips
export const fetchClips = (sport?: string) =>
  get<{ clips: Clip[]; total: number }>(`/clips${sport ? `?sport=${sport}` : ""}`);

export const deleteClip = (clipId: string) => del(`/clips/${clipId}`);

// Extractions
export const fetchExtractions = (clipId: string) =>
  get<{ extractions: Extraction[] }>(`/clips/${clipId}/extractions`);

export const fetchFrames = (extractionId: string, limit = 50) =>
  get<{ frames: Frame[] }>(`/extractions/${extractionId}/frames?limit=${limit}`);

// Inference
export const fetchInferenceRun = (runId: string) =>
  get<InferenceRun>(`/inference/${runId}`);

export const fetchPersons = (runId: string) =>
  get<{ persons: TrackedPerson[] }>(`/inference/${runId}/persons`);

export const fetchBiomechanics = (runId: string, personId: number) =>
  get<BiomechanicsTimeline>(`/inference/${runId}/biomechanics?person_id=${personId}`);

export const fetchRisks = (runId: string, personId?: number, severity?: string) => {
  const params = new URLSearchParams();
  if (personId !== undefined) params.set("person_id", String(personId));
  if (severity) params.set("severity", severity);
  return get<{ events: RiskEvent[] }>(`/inference/${runId}/risks?${params}`);
};

export const fetchMesh = (runId: string, personId: number, frameSeq: number) =>
  get<MeshData>(`/inference/${runId}/mesh?person_id=${personId}&frame_seq=${frameSeq}`);

export const fetchInsights = (runId: string) =>
  get<{ insights: Insight[] }>(`/inference/${runId}/insights`);

// Video
export const fetchVideoUrl = (clipId: string) =>
  get<{ url: string }>(`/clips/${clipId}/video-url`);

// Bboxes (lightweight)
export const fetchBboxes = (runId: string) =>
  get<{ bboxes: BboxEntry[] }>(`/inference/${runId}/bboxes`);

// Person update
export async function updatePerson(runId: string, personId: number, updates: { label?: string; team?: string; color?: string }) {
  const res = await fetch(`${API}/inference/${runId}/persons/${personId}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(updates),
  });
  if (!res.ok) throw new Error(`PATCH person: ${res.status}`);
  return res.json();
}

// Interactions
export const fetchInteractions = (runId: string, phase?: string) => {
  const params = phase ? `?phase=${phase}` : "";
  return get<{ events: InteractionEvent[] }>(`/inference/${runId}/interactions${params}`);
};

// Runs for a clip
export const fetchRunsForClip = (clipId: string) =>
  get<{ runs: InferenceRun[] }>(`/clips/${clipId}/runs`);

// Recent runs
export const fetchRecentRuns = (limit = 5) =>
  get<{ runs: InferenceRun[] }>(`/inference/recent?limit=${limit}`);

// ── Types ──────────────────────────────────────────────────

export interface Clip {
  clip_id: string;
  filename: string;
  sport: string;
  recording_fps: number | null;
  clip_duration_s: number | null;
  resolution_w: number | null;
  resolution_h: number | null;
  frame_count: number | null;
  source: string | null;
  original_url: string | null;
  run_count: number;
  created_at: string;
}

export interface Extraction {
  id: string;
  clip_id: string;
  strategy: string;
  frames_extracted: number | null;
  created_at: string;
}

export interface Frame {
  seq: number;
  global_index: number;
  timestamp_s: number;
  storage_path: string;
  url: string;
  width: number;
  height: number;
}

export interface InferenceRun {
  id: string;
  clip_id: string;
  model_name: string;
  tracker_name: string | null;
  persons_detected: number | null;
  frames_processed: number | null;
  status: string;
  total_latency_ms: number | null;
  created_at: string;
}

export interface TrackedPerson {
  person_id: number;
  label: string | null;
  team: string | null;
  color: string | null;
  total_frames: number | null;
  avg_confidence: number | null;
}

export interface BiomechanicsTimeline {
  person_id: number;
  frames: BiomechanicsFrame[];
  thresholds: Record<string, number>;
}

export interface BiomechanicsFrame {
  frame_seq: number;
  timestamp_s: number;
  knee_valgus_l: number | null;
  knee_valgus_r: number | null;
  knee_flexion_l: number | null;
  knee_flexion_r: number | null;
  hip_abduction_l: number | null;
  trunk_lateral_flexion: number | null;
}

export interface RiskEvent {
  frame_seq: number;
  person_id: number;
  event_type: string;
  severity: string;
  description: string;
  metric_name: string;
  metric_value: number;
  threshold: number;
}

export interface BboxEntry {
  person_id: number;
  frame_seq: number;
  bbox_x1: number;
  bbox_y1: number;
  bbox_x2: number;
  bbox_y2: number;
  detection_confidence: number;
}

export interface MeshData {
  person_id: number;
  frame_seq: number;
  vertices: number[][];
  faces: number[][];
  cam_t: number[];
  focal_length: number;
  bbox: number[];
}

export interface InteractionEvent {
  person_a_id: number;
  person_b_id: number;
  frame_seq: number;
  min_distance: number;
  closing_speed: number;
  phase: "neutral" | "approaching" | "contact" | "close" | "separating";
  person_a_decel: number;
  person_b_decel: number;
  person_a_cod_angle: number;
  person_b_cod_angle: number;
  risk_concurrent: boolean;
}

export interface Insight {
  id: string;
  risk_level: string;
  movement_summary: string | null;
  risk_assessment: string | null;
  shoe_interaction_notes: string | null;
  training_recommendations: string | null;
  key_moments: { frame: number; description: string; severity: string }[];
  model_name: string;
  created_at: string;
}

// ── ACL Pilot (local file-based runs) ──────────────────────

export interface AclPilotRun {
  clip_name: string;
  fit_quality: "usable" | "limited" | "poor";
  scenario_tag: string;
  window_frames: string;
  candidate_frame: number | null;
  peak_knee_valgus: number | null;
  min_knee_flexion: number | null;
  risk_event_count: number;
  num_persons: number;
  bboxes: number[][];
  img_w: number;
  img_h: number;
  view_type: string;
  takeaway: string;
  has_candidate_image: boolean;
  has_strip_image: boolean;
  has_mesh: boolean;
  has_rendered_video: boolean;
}

export const fetchAclPilotRuns = () =>
  get<{ runs: AclPilotRun[]; output_dir: string }>("/acl-pilot/runs");

export interface PersonBiomechanics {
  person_id: number;
  frames: BiomechanicsFrame[];
}

export const fetchAclPilotBiomechanics = (clipName: string) =>
  get<{ persons: PersonBiomechanics[]; thresholds: Record<string, number> }>(
    `/acl-pilot/runs/${encodeURIComponent(clipName)}/biomechanics`
  );

export interface TrackingEntry {
  frame_idx: number;
  person_idx: number;
  timestamp_s: number;
  bbox: [number, number, number, number];
  confidence: number;
}

export const fetchAclPilotTracking = (clipName: string) =>
  get<{ tracking: TrackingEntry[]; fps: number; img_w: number | null; img_h: number | null }>(
    `/acl-pilot/runs/${encodeURIComponent(clipName)}/tracking`
  );

export const fetchAclPilotRisks = (clipName: string) =>
  get<{ events: RiskEvent[] }>(`/acl-pilot/runs/${encodeURIComponent(clipName)}/risks`);

export const aclPilotImageUrl = (clipName: string, filename: string) =>
  `${process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"}/acl-pilot/runs/${encodeURIComponent(clipName)}/image/${filename}`;

export const aclPilotVideoUrl = (clipName: string) =>
  `${process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"}/acl-pilot/video/${encodeURIComponent(clipName)}`;

export const aclPilotRenderedVideoUrl = (clipName: string) =>
  `${process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"}/acl-pilot/runs/${encodeURIComponent(clipName)}/rendered-video`;

// ── Per-frame pipeline artifacts (merged SAM 2 video + SAM 3D) ──────

export interface AclStageFrame {
  seq: number;
  urls: {
    input?: string;
    yolo?: string;
    mask_overlay?: string;
    mesh?: string;
    side_by_side?: string;
    masks?: string[];
  };
}

export interface AclStageFramesResponse {
  clip_name: string;
  frame_count: number;
  frames: AclStageFrame[];
}

/** Resolve a backend-relative artifact path (`/acl-pilot/runs/.../frame/…`) into an absolute URL. */
export const aclFrameArtifactUrl = (pathOrUrl: string) =>
  pathOrUrl.startsWith("http")
    ? pathOrUrl
    : `${process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"}${pathOrUrl}`;

export const fetchAclPilotFrames = (clipName: string) =>
  get<AclStageFramesResponse>(`/acl-pilot/runs/${encodeURIComponent(clipName)}/frames`);

export const localVideoUrl = (path: string) =>
  `${process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"}/serve-local-video?path=${encodeURIComponent(path)}`;

// ── Person Detection (local YOLO) ──────────────────────────

export interface DetectedPerson {
  person_idx: number;
  bbox: [number, number, number, number]; // [x1, y1, x2, y2]
  confidence: number;
}

export interface DetectionResult {
  frame_number: number;
  img_w: number;
  img_h: number;
  fps: number;
  total_frames: number;
  detections: DetectedPerson[];
}

export async function detectPersons(
  videoPath: string,
  frameNumber: number = 0,
): Promise<DetectionResult> {
  const res = await fetch(`${API}/acl-pilot/detect`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ video_path: videoPath, frame_number: frameNumber }),
  });
  if (!res.ok) throw new Error(`POST /acl-pilot/detect: ${res.status}`);
  return res.json();
}

export function streamAnalysis(
  videoPath: string,
  bboxes: [number, number, number, number][],
  numFrames: number,
  onEvent: (payload: SSEPayload) => void,
  options: {
    anchorFrame?: number;
    useSam2Video?: boolean;
    ablation?: boolean;
  } = {},
): AbortController {
  return streamSSE("/acl-pilot/analyze", {
    video_path: videoPath,
    bboxes,
    num_frames: numFrames,
    anchor_frame: options.anchorFrame,
    use_sam2_video: options.useSam2Video ?? true,
    ablation: options.ablation ?? false,
  }, onEvent);
}

// Legacy /inference/{run_id}/stages gallery endpoints were removed 2026-04-16.
// Per-frame artifacts now live on each ACL-pilot run — see `fetchAclPilotFrames`
// above.
