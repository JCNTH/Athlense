"use client";

import { Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "next/navigation";
import dynamic from "next/dynamic";
import {
  fetchClips, fetchPersons, fetchBiomechanics, fetchFrames, fetchExtractions,
  fetchVideoUrl, fetchBboxes, updatePerson, streamSSE,
  type Clip, type TrackedPerson, type BiomechanicsFrame, type Frame, type BboxEntry,
  type SSEPayload,
} from "@/lib/api";
import { SSEProgress } from "@/components/SSEProgress";
import { Sparkline } from "@/components/Sparkline";
import { BboxOverlays } from "@/components/BboxOverlays";
import { ctrlBtnStyle } from "@/lib/styles";

const MeshViewer = dynamic(() => import("@/components/MeshViewer").then((m) => m.MeshViewer), { ssr: false });

export default function WorkspacePageWrapper() {
  return <Suspense fallback={<div style={{ display: "flex", alignItems: "center", justifyContent: "center", height: "calc(100vh - 40px)", color: "var(--text-muted)" }}>Loading...</div>}><WorkspacePage /></Suspense>;
}

function WorkspacePage() {
  const params = useSearchParams();
  const clipParam = params.get("clip");

  // Config
  const [clips, setClips] = useState<Clip[]>([]);
  const [selectedClip, setSelectedClip] = useState(clipParam || "");
  const model = "sam3d-body-dinov3";
  const [numFrames, setNumFrames] = useState(30);

  // Pipeline state
  const [inferEvent, setInferEvent] = useState<SSEPayload | null>(null);
  const [runId, setRunId] = useState<string | null>(null);
  const [persons, setPersons] = useState<TrackedPerson[]>([]);
  const [selectedPerson, setSelectedPerson] = useState(0);
  const [enabledPersons, setEnabledPersons] = useState<Set<number>>(new Set());
  const [biomechanics, setBiomechanics] = useState<BiomechanicsFrame[]>([]);
  const [frames, setFrames] = useState<Frame[]>([]);
  const [currentFrame, setCurrentFrame] = useState(0);
  const [viewMode, setViewMode] = useState<"video" | "annotated" | "mesh">("video");

  // Video state (state-driven, not mutable ref)
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [videoDuration, setVideoDuration] = useState(0);
  const [videoTime, setVideoTime] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const videoRef = useRef<HTMLVideoElement>(null);
  const videoContainerRef = useRef<HTMLDivElement>(null);

  // Bbox data
  const [bboxMap, setBboxMap] = useState<Map<number, BboxEntry[]>>(new Map());

  // Person editing
  const [editingPerson, setEditingPerson] = useState<number | null>(null);
  const [editLabel, setEditLabel] = useState("");

  // ── Data loading ──

  useEffect(() => {
    fetchClips().then(({ clips }) => setClips(clips));
  }, []);

  useEffect(() => {
    if (clipParam && !selectedClip) setSelectedClip(clipParam);
  }, [clipParam, selectedClip]);

  const loadResults = useCallback(async (rid: string) => {
    try {
      const [{ persons: p }, { bboxes }] = await Promise.all([
        fetchPersons(rid),
        fetchBboxes(rid),
      ]);
      setPersons(p);
      setEnabledPersons(new Set(p.map((pp) => pp.person_id)));

      // Build bbox lookup: frame_seq -> BboxEntry[]
      const map = new Map<number, BboxEntry[]>();
      for (const b of bboxes) {
        if (!map.has(b.frame_seq)) map.set(b.frame_seq, []);
        map.get(b.frame_seq)!.push(b);
      }
      setBboxMap(map);

      if (p.length > 0) {
        setSelectedPerson(p[0].person_id);
        const bio = await fetchBiomechanics(rid, p[0].person_id);
        setBiomechanics(bio.frames);
        // Auto-switch to annotated view when we have data
        setViewMode("annotated");
      }
    } catch (err) {
      console.error("Failed to load inference results:", err);
      setPersons([]);
      setBiomechanics([]);
      setBboxMap(new Map());
    }
  }, []);

  const loadPersonBiomechanics = useCallback(async (pid: number) => {
    if (!runId) return;
    try {
      const bio = await fetchBiomechanics(runId, pid);
      setBiomechanics(bio.frames);
    } catch (err) {
      console.error("Failed to load biomechanics:", err);
      setBiomechanics([]);
    }
  }, [runId]);

  const loadFramesForClip = useCallback(async (clipId: string) => {
    try {
      const { extractions } = await fetchExtractions(clipId);
      if (extractions.length > 0) {
        const { frames: f } = await fetchFrames(extractions[0].id, 100);
        setFrames(f);
        setCurrentFrame(0);
      }
    } catch (err) {
      console.error("Failed to load frames:", err);
    }
  }, []);

  useEffect(() => {
    if (!selectedClip) return;
    loadFramesForClip(selectedClip);
    fetchVideoUrl(selectedClip).then(({ url }) => setVideoUrl(url)).catch(() => setVideoUrl(null));
  }, [selectedClip, loadFramesForClip]);

  // ── Inference ──

  const handleRun = () => {
    if (!selectedClip) return;
    setInferEvent({ step: "starting", status: "active", detail: "Connecting to server...", pct: 0 });
    setPersons([]);
    setBiomechanics([]);
    setBboxMap(new Map());

    streamSSE(`/clips/${selectedClip}/infer`, {
      model, num_frames: numFrames,
      confidence_threshold: 0.5, frame_strategy: "uniform_count",
    }, (ev) => {
      setInferEvent(ev);
      if (ev.step === "complete" && ev.status === "done" && ev.data?.inference_run_id) {
        const rid = ev.data.inference_run_id as string;
        setRunId(rid);
        loadResults(rid);
        loadFramesForClip(selectedClip);
        setTimeout(() => setInferEvent(null), 5000);
      }
    });
  };

  // ── Frame sync: video time → nearest extracted frame ──

  const nearestFrameSeq = useMemo(() => {
    if (frames.length === 0) return 0;
    let best = 0;
    let bestDist = Infinity;
    for (let i = 0; i < frames.length; i++) {
      const dist = Math.abs(frames[i].timestamp_s - videoTime);
      if (dist < bestDist) { bestDist = dist; best = i; }
    }
    return frames[best]?.seq ?? 0;
  }, [frames, videoTime]);

  // ── Person selection ──

  const togglePerson = (pid: number) => {
    setEnabledPersons((prev) => {
      const next = new Set(prev);
      if (next.has(pid)) next.delete(pid); else next.add(pid);
      return next;
    });
  };

  const selectPerson = (pid: number) => {
    setSelectedPerson(pid);
    loadPersonBiomechanics(pid);
  };

  // ── Person labeling ──

  const startEditing = (p: TrackedPerson) => {
    setEditingPerson(p.person_id);
    setEditLabel(p.label || `Person ${p.person_id}`);
  };

  const saveLabel = async (pid: number) => {
    if (!runId) return;
    try {
      await updatePerson(runId, pid, { label: editLabel });
      setPersons((prev) => prev.map((p) => p.person_id === pid ? { ...p, label: editLabel } : p));
    } catch (err) {
      console.error("Failed to update person:", err);
    }
    setEditingPerson(null);
  };

  // ── Bbox overlay computation ──

  const currentBboxes = bboxMap.get(nearestFrameSeq) || [];
  const enabledBboxes = currentBboxes.filter((b) => enabledPersons.has(b.person_id));

  const currentBio = biomechanics[currentFrame];

  // ── Render ──

  return (
    <div style={{ display: "flex", height: "calc(100vh - 40px)" }}>
      {/* ── Left: Config ── */}
      <div style={{ width: 220, flexShrink: 0, padding: "16px 14px", borderRight: "1px solid var(--divider)", overflowY: "auto", display: "flex", flexDirection: "column", gap: 16 }}>
        <div>
          <Label>Clip</Label>
          <select value={selectedClip} onChange={(e) => setSelectedClip(e.target.value)} style={selectStyle}>
            <option value="">Select a clip...</option>
            {clips.map((c) => (
              <option key={c.clip_id} value={c.clip_id}>{c.filename}</option>
            ))}
          </select>
        </div>

        <div>
          <Label>Model</Label>
          <p style={{ fontSize: 12, color: "var(--text)", padding: "5px 7px" }}>SAM 3D Body</p>
        </div>

        <div>
          <Label>Frames</Label>
          <input type="number" value={numFrames} onChange={(e) => setNumFrames(parseInt(e.target.value) || 30)} style={{ ...inputStyle, fontFamily: "var(--font-mono)" }} />
        </div>

        <SSEProgress event={inferEvent} />

        <button
          onClick={handleRun}
          disabled={!selectedClip || inferEvent?.status === "active"}
          style={{
            width: "100%", padding: "9px 0", borderRadius: 5, border: "none",
            background: inferEvent?.status === "active" ? "var(--text-muted)" : "var(--primary)",
            color: "#fff", fontSize: 12, fontWeight: 600, cursor: "pointer", fontFamily: "inherit",
            opacity: !selectedClip ? 0.4 : 1,
          }}
        >
          {inferEvent?.status === "active" ? "Running..." : "Run Analysis"}
        </button>

        {runId && (
          <a href={`/results?run=${runId}`} style={{ display: "block", textAlign: "center", padding: "7px 0", borderRadius: 5, fontSize: 11, fontWeight: 600, color: "var(--primary)", background: "var(--primary-light)", textDecoration: "none" }}>
            Full Results →
          </a>
        )}
      </div>

      {/* ── Center: Video / Annotated / Mesh ── */}
      <div style={{ flex: 1, display: "flex", flexDirection: "column", minWidth: 0 }}>
        {/* Mode toggle */}
        <div style={{ display: "flex", gap: 2, padding: "8px 14px", background: "var(--surface)", borderBottom: "1px solid var(--divider)" }}>
          {(["video", "annotated", "mesh"] as const).map((m) => (
            <button
              key={m}
              onClick={() => setViewMode(m)}
              style={{
                padding: "3px 12px", borderRadius: 4, border: "none", cursor: "pointer",
                fontSize: 11, fontWeight: viewMode === m ? 600 : 400, fontFamily: "inherit",
                background: viewMode === m ? "var(--text)" : "transparent",
                color: viewMode === m ? "var(--surface)" : "var(--text-muted)",
              }}
            >
              {m === "video" ? "Video" : m === "annotated" ? "Annotated" : "3D Mesh"}
            </button>
          ))}
          {viewMode === "annotated" && persons.length > 0 && (
            <span style={{ marginLeft: "auto", fontSize: 10, fontFamily: "var(--font-mono)", color: "var(--text-muted)", alignSelf: "center" }}>
              {enabledPersons.size}/{persons.length} persons
            </span>
          )}
        </div>

        {/* Viewer */}
        <div ref={videoContainerRef} style={{ flex: 1, position: "relative", overflow: "hidden" }}>
          {viewMode === "mesh" ? (
            <MeshViewer
              runId={runId ?? undefined}
              personId={runId ? selectedPerson : undefined}
              frameSeq={runId && frames.length > 0 ? frames[currentFrame]?.seq : undefined}
            />
          ) : (
            <div style={{ width: "100%", height: "100%", background: "#1a1a16", display: "flex", alignItems: "center", justifyContent: "center", position: "relative" }}>
              {videoUrl ? (
                <>
                  <video
                    ref={videoRef}
                    src={videoUrl}
                    style={{ maxWidth: "100%", maxHeight: "100%", objectFit: "contain" }}
                    preload="auto"
                    playsInline
                    muted
                    onLoadedMetadata={(e) => {
                      setVideoDuration(e.currentTarget.duration);
                      e.currentTarget.pause();
                    }}
                    onTimeUpdate={(e) => setVideoTime(e.currentTarget.currentTime)}
                    onPlay={() => setIsPlaying(true)}
                    onPause={() => setIsPlaying(false)}
                  />
                  {/* Bbox overlays (only in annotated mode) */}
                  {viewMode === "annotated" && enabledBboxes.length > 0 && videoRef.current && (
                    <BboxOverlays
                      bboxes={enabledBboxes}
                      persons={persons}
                      selectedPerson={selectedPerson}
                      videoEl={videoRef.current}
                      containerEl={videoContainerRef.current}
                      onClickPerson={(pid) => selectPerson(pid)}
                    />
                  )}
                </>
              ) : frames[currentFrame]?.url ? (
                <img src={frames[currentFrame].url} alt={`Frame ${currentFrame}`} style={{ maxWidth: "100%", maxHeight: "100%", objectFit: "contain" }} />
              ) : (
                <div style={{ textAlign: "center" }}>
                  <p style={{ fontSize: 13, fontFamily: "var(--font-mono)", color: "#5a5a4e" }}>
                    {frames.length > 0 ? `Frame ${currentFrame + 1} / ${frames.length}` : "No frames extracted"}
                  </p>
                  <p style={{ fontSize: 11, color: "#3a3a32", marginTop: 4 }}>
                    {selectedClip ? "Run analysis to see frames" : "Select a clip"}
                  </p>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Scrubber + Controls */}
        <div style={{ display: "flex", alignItems: "center", gap: 8, padding: "8px 14px", background: "var(--surface)", borderTop: "1px solid var(--divider)" }}>
          {videoUrl && (
            <>
              <button
                onClick={() => { const v = videoRef.current; if (!v) return; if (v.paused) v.play(); else v.pause(); }}
                style={ctrlBtnStyle}
              >{isPlaying ? "⏸" : "▶"}</button>
              <button onClick={() => { const v = videoRef.current; if (v) { v.currentTime = Math.max(0, v.currentTime - 1 / 24); v.pause(); } }} style={ctrlBtnStyle} title="Previous frame">◀</button>
              <button onClick={() => { const v = videoRef.current; if (v) { v.currentTime = Math.min(v.duration, v.currentTime + 1 / 24); v.pause(); } }} style={ctrlBtnStyle} title="Next frame">▶</button>
            </>
          )}
          <input
            type="range"
            min={0}
            max={videoUrl ? Math.floor(videoDuration * 100) : Math.max(frames.length - 1, biomechanics.length - 1, 0)}
            value={videoUrl ? Math.floor(videoTime * 100) : currentFrame}
            onChange={(e) => {
              const val = parseInt(e.target.value);
              if (videoUrl && videoRef.current) {
                videoRef.current.currentTime = val / 100;
                videoRef.current.pause();
              } else {
                setCurrentFrame(val);
              }
            }}
            style={{ flex: 1, accentColor: "var(--primary)" }}
          />
          <span style={{ fontSize: 10, fontFamily: "var(--font-mono)", color: "var(--text-muted)", minWidth: 50, textAlign: "right" }}>
            {videoUrl ? `${videoTime.toFixed(1)}s` : `${currentFrame + 1}/${Math.max(frames.length, biomechanics.length, 1)}`}
          </span>
        </div>
      </div>

      {/* ── Right: Persons + Metrics ── */}
      <div style={{ width: 240, flexShrink: 0, padding: "14px 12px", borderLeft: "1px solid var(--divider)", overflowY: "auto", display: "flex", flexDirection: "column", gap: 14 }}>
        <div>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
            <Label>Tracked Persons</Label>
            {persons.length > 0 && (
              <span style={{ fontSize: 9, fontFamily: "var(--font-mono)", color: "var(--text-muted)" }}>
                {enabledPersons.size}/{persons.length}
              </span>
            )}
          </div>
          {persons.length === 0 ? (
            <p style={{ fontSize: 11, color: "var(--text-muted)", padding: "8px 0" }}>Run analysis to see tracked persons.</p>
          ) : (
            persons.map((p) => (
              <div
                key={p.person_id}
                style={{
                  display: "flex", alignItems: "center", gap: 6,
                  padding: "6px 8px", borderRadius: 4,
                  background: selectedPerson === p.person_id ? "var(--hover)" : "transparent",
                  transition: "background 0.15s", marginBottom: 2,
                }}
              >
                {/* Checkbox to enable/disable */}
                <input
                  type="checkbox"
                  checked={enabledPersons.has(p.person_id)}
                  onChange={() => togglePerson(p.person_id)}
                  style={{ accentColor: p.color || "var(--primary)", cursor: "pointer", margin: 0 }}
                />
                {/* Color dot */}
                <span style={{ width: 8, height: 8, borderRadius: "50%", background: p.color || "var(--primary)", flexShrink: 0, opacity: enabledPersons.has(p.person_id) ? 1 : 0.3 }} />
                {/* Label (editable) */}
                {editingPerson === p.person_id ? (
                  <input
                    value={editLabel}
                    onChange={(e) => setEditLabel(e.target.value)}
                    onBlur={() => saveLabel(p.person_id)}
                    onKeyDown={(e) => { if (e.key === "Enter") saveLabel(p.person_id); if (e.key === "Escape") setEditingPerson(null); }}
                    autoFocus
                    style={{ flex: 1, fontSize: 11, padding: "2px 4px", borderRadius: 3, border: "1px solid var(--primary)", background: "var(--surface)", color: "var(--text)", fontFamily: "inherit", outline: "none" }}
                  />
                ) : (
                  <button
                    onClick={() => selectPerson(p.person_id)}
                    onDoubleClick={() => startEditing(p)}
                    style={{ flex: 1, fontSize: 11, fontWeight: 500, color: enabledPersons.has(p.person_id) ? "var(--text)" : "var(--text-muted)", background: "none", border: "none", cursor: "pointer", textAlign: "left", padding: 0, fontFamily: "inherit" }}
                    title="Click to select, double-click to rename"
                  >
                    {p.label || `Person ${p.person_id}`}
                  </button>
                )}
                {/* Confidence */}
                {p.avg_confidence != null && (
                  <span style={{ fontSize: 9, fontFamily: "var(--font-mono)", color: "var(--text-muted)" }}>
                    {(p.avg_confidence * 100).toFixed(0)}%
                  </span>
                )}
              </div>
            ))
          )}
        </div>

        {/* Quick metrics for selected person at current frame */}
        {currentBio && (
          <div>
            <Label>Frame Metrics</Label>
            {[
              { k: "Knee valgus L", v: currentBio.knee_valgus_l, danger: 12 },
              { k: "Knee valgus R", v: currentBio.knee_valgus_r, danger: 12 },
              { k: "Knee flexion L", v: currentBio.knee_flexion_l, dangerBelow: 30 },
              { k: "Knee flexion R", v: currentBio.knee_flexion_r, dangerBelow: 30 },
              { k: "Hip abduction L", v: currentBio.hip_abduction_l },
              { k: "Trunk lat flex", v: currentBio.trunk_lateral_flexion, danger: 15 },
            ].map((row) => {
              const isRisk = row.v !== null && ((row.danger && row.v > row.danger) || (row.dangerBelow && row.v < row.dangerBelow));
              return (
                <div key={row.k} style={{ display: "flex", justifyContent: "space-between", padding: "3px 0", fontSize: 11 }}>
                  <span style={{ color: "var(--text-muted)" }}>{row.k}</span>
                  <span style={{ fontFamily: "var(--font-mono)", fontWeight: isRisk ? 600 : 400, color: isRisk ? "var(--danger)" : "var(--text)" }}>
                    {row.v !== null ? `${row.v.toFixed(1)}°` : "—"}
                  </span>
                </div>
              );
            })}
          </div>
        )}

        {/* Sparkline */}
        {biomechanics.length > 0 && (
          <Sparkline data={biomechanics.map((b) => b.knee_valgus_l ?? 0)} threshold={12} label="Knee Valgus L" thresholdLabel="threshold 12°" currentFrame={currentFrame} />
        )}
      </div>
    </div>
  );
}

// ── Micro components ──

function Label({ children }: { children: React.ReactNode }) {
  return (
    <p style={{ fontSize: 10, fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.04em", marginBottom: 6 }}>
      {children}
    </p>
  );
}


const selectStyle: React.CSSProperties = {
  width: "100%", fontSize: 12, padding: "6px 8px", borderRadius: 5,
  border: "1px solid var(--divider)", background: "var(--surface)", color: "var(--text)", fontFamily: "inherit",
};

const inputStyle: React.CSSProperties = {
  width: "100%", fontSize: 12, padding: "6px 8px", borderRadius: 5,
  border: "1px solid var(--divider)", background: "var(--surface)", color: "var(--text)",
};

