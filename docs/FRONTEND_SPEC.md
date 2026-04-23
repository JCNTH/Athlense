# Athlense — Frontend Specification

**Stack:** Next.js 16, React 19, TypeScript, Tailwind CSS 4, React Three Fiber
**Design:** Plus Jakarta Sans + IBM Plex Mono, warm cream palette, inline styles, no borders

---

## Pages & Routing

| Route | Tab | Purpose |
|-------|-----|---------|
| `/` | Library | Upload videos, browse clips, link to workspace |
| `/workspace` | Workspace | Select clip → configure → run analysis → view tracking + mesh |
| `/results` | Results | Biomechanics dashboard, AI insights, model comparison |

---

## Tab 1: Library (`/`)

**Purpose:** Video ingestion and clip management.

**Sections:**
1. **Upload area** — drag-drop zone + YouTube URL input with trim (start_s, end_s)
2. **Clip list** — rows with thumbnail, filename, sport, duration, fps, run count badge
3. **Click a clip** → navigates to `/workspace?clip={clip_id}`

**API calls:**
- `GET /clips` — list clips
- `POST /upload` (SSE) — file upload
- `POST /upload/youtube` (SSE) — YouTube ingest
- `DELETE /clips/{id}` — delete clip

**Components:**
- `UploadZone` — drag-drop + URL input
- `ClipList` — clip rows with metadata
- `SSEProgress` — reusable progress indicator for streaming operations

---

## Tab 2: Workspace (`/workspace?clip={clip_id}`)

**Purpose:** The main analysis interface. Three-panel layout.

**Layout:** Full viewport height (`calc(100vh - 40px)`)

### Left Panel (200px) — Configuration
- Clip selector dropdown
- Model radio group (SAM 3D Body, Multi-HMR)
- Tracker radio group (BoT-SORT, ByteTrack)
- Frame count / strategy selector
- Confidence threshold slider
- **Run Analysis** button (triggers SSE stream)
- SSE progress bar during inference

### Center Panel (flex) — Video + 3D Viewer
- **Mode toggle:** Video | 3D Mesh
  - **Video mode:** Frame display with bounding box overlays, color-coded per person
  - **3D Mesh mode:** React Three Fiber interactive viewer, synced to frame scrubber
- **Frame scrubber** — range input, syncs video frame + mesh + right panel metrics
- **Overlay toggles:** Boxes | Skeleton | Mesh (toggle buttons below scrubber)

### Right Panel (200px) — Persons + Metrics
- **Tracked persons list** — colored dots, labels, risk badges
- Click person → selects them, highlights their bbox/mesh
- **Quick metrics** — knee valgus, flexion, confidence for selected person at current frame
- **Mini sparkline** — knee valgus over time with threshold line + frame marker
- **Full Results →** link to Results tab

**API calls:**
- `POST /clips/{id}/infer` (SSE) — run full pipeline
- `GET /inference/{run_id}/persons` — tracked persons
- `GET /inference/{run_id}/biomechanics?person_id=X` — timeline data
- `GET /inference/{run_id}/mesh?person_id=X&frame_seq=Y` — mesh for 3D viewer

**Components:**
- `ConfigPanel` — model/tracker/params selection
- `VideoViewer` — frame display with bbox overlays
- `MeshViewer3D` — React Three Fiber (already built, needs frame syncing)
- `FrameScrubber` — range input + frame counter
- `PersonList` — tracked person cards
- `PersonMetrics` — quick stats for selected person
- `MiniSparkline` — SVG inline chart

---

## Tab 3: Results (`/results?run={run_id}`)

**Purpose:** Deep analysis, AI insights, comparison.

**Sub-views** (pill toggle at top):
1. **Biomechanics** — joint metrics table, sparkline charts, risk events timeline
2. **AI Insights** — Claude-generated analysis cards with movement summary, risk assessment, shoe interaction notes, training recommendations
3. **Compare** — side-by-side model comparison tables + bar charts

### Biomechanics View
- Summary cards: Risk Level, Peak Valgus, Min Flexion
- Joint metrics table: metric | value | threshold | risk flag
- Sparkline charts: valgus + flexion over time with danger zones
- Risk events list: frame, type, severity, description
- ACL risk factor checklist

### AI Insights View
- **Generate Insights** button → calls `POST /inference/{run_id}/insights` (SSE)
- Cards with left-border color coding:
  - Blue (`#4f5d75`): Movement Summary
  - Red (`#8b3a3a`): Risk Assessment
  - Amber: Shoe Interaction Notes (ASICS-specific)
  - Green (`#3e6b52`): Training Recommendations
- Key moments timeline with frame links (click to jump to workspace)

### Compare View
- Model comparison table: model | MPJPE | latency | persons | risk flags
- Bar charts for key metrics
- Select 2+ inference runs to compare side-by-side

**API calls:**
- `GET /inference/{run_id}/biomechanics?person_id=X`
- `GET /inference/{run_id}/risks`
- `POST /inference/{run_id}/insights` (SSE)
- `GET /inference/{run_id}/insights`

**Components:**
- `BiomechanicsPanel` — metrics table + sparklines + risk events
- `InsightsPanel` — AI insight cards
- `ComparePanel` — comparison tables + charts
- `Sparkline` — reusable SVG chart with threshold overlay

---

## Shared Components

| Component | Purpose |
|-----------|---------|
| `Navbar` | 3 tabs (Library / Workspace / Results), brand |
| `SSEProgress` | Real-time progress bar for streaming operations |
| `MeshViewer3D` | React Three Fiber interactive 3D mesh viewer |
| `Sparkline` | SVG inline chart with threshold overlay |
| `PersonBadge` | Colored dot + label + risk level |

---

## API Client (`src/lib/api.ts`)

Follows VLM-RC-1 pattern:

```typescript
const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

// SSE streaming helper
export function streamSSE(
  url: string,
  body: object,
  onEvent: (step: string, status: string, detail: string, data?: any) => void
): AbortController {
  const controller = new AbortController();
  fetch(`${API_BASE}${url}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal: controller.signal,
  }).then(async (res) => {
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
          const payload = JSON.parse(line.slice(6));
          onEvent(payload.step, payload.status, payload.detail, payload.data);
        }
      }
    }
  });
  return controller;
}

// REST helpers
export async function fetchClips() { ... }
export async function fetchPersons(runId: string) { ... }
export async function fetchBiomechanics(runId: string, personId: number) { ... }
export async function fetchMesh(runId: string, personId: number, frameSeq: number) { ... }
export async function fetchInsights(runId: string) { ... }
```

---

## Design Tokens (CSS Variables)

```css
:root {
  --bg: #f4f3ee;
  --surface: #fafaf7;
  --text: #1a1a10;
  --text-secondary: #4a4a36;
  --text-muted: #8a8a6e;
  --divider: rgba(0,0,0,0.06);
  --hover: rgba(0,0,0,0.03);
  --primary: #4f5d75;
  --primary-light: rgba(79,93,117,0.08);
  --danger: #8b3a3a;
  --danger-light: rgba(139,58,58,0.07);
  --success: #3e6b52;
  --success-light: rgba(62,107,82,0.07);
}
```

Font: Plus Jakarta Sans (body) + IBM Plex Mono (data/code)
