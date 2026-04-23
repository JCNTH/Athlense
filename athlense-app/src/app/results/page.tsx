"use client";

import { Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "next/navigation";
import {
  fetchPersons, fetchBiomechanics, fetchRisks, fetchInsights, fetchRecentRuns,
  fetchBboxes, fetchVideoUrl, fetchInferenceRun, fetchFrames, fetchExtractions,
  streamSSE,
  type TrackedPerson, type BiomechanicsFrame, type RiskEvent, type Insight,
  type SSEPayload, type InferenceRun, type BboxEntry, type Frame,
} from "@/lib/api";
import { SSEProgress } from "@/components/SSEProgress";
import { Sparkline } from "@/components/Sparkline";
import { ComparePanel } from "@/components/ComparePanel";
import { ctrlBtnStyle } from "@/lib/styles";

type View = "biomechanics" | "insights" | "compare";

export default function ResultsPageWrapper() {
  return <Suspense fallback={<div style={{ padding: 40, textAlign: "center", color: "var(--text-muted)" }}>Loading...</div>}><ResultsPage /></Suspense>;
}

function ResultsPage() {
  const params = useSearchParams();
  const runParam = params.get("run");

  const [runId, setRunId] = useState<string | null>(runParam);
  const [runMeta, setRunMeta] = useState<InferenceRun | null>(null);
  const [view, setView] = useState<View>("biomechanics");
  const [persons, setPersons] = useState<TrackedPerson[]>([]);
  const [selectedPerson, setSelectedPerson] = useState(0);
  const [biomechanics, setBiomechanics] = useState<BiomechanicsFrame[]>([]);
  const [risks, setRisks] = useState<RiskEvent[]>([]);
  const [insights, setInsights] = useState<Insight[]>([]);
  const [insightEvent, setInsightEvent] = useState<SSEPayload | null>(null);

  // Video + bbox state
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [videoDuration, setVideoDuration] = useState(0);
  const [videoTime, setVideoTime] = useState(0);
  const [frames, setFrames] = useState<Frame[]>([]);
  const [bboxMap, setBboxMap] = useState<Map<number, BboxEntry[]>>(new Map());
  const [isPlaying, setIsPlaying] = useState(false);
  const videoRef = useRef<HTMLVideoElement>(null);
  const videoContainerRef = useRef<HTMLDivElement>(null);

  // Auto-load recent runs when no run specified
  useEffect(() => {
    if (!runParam) {
      fetchRecentRuns(5).then(({ runs }) => {
        if (runs.length > 0 && !runId) setRunId(runs[0].id);
      }).catch((err) => console.warn("fetchRecentRuns failed:", err));
    }
  }, [runParam, runId]);

  const loadData = useCallback(async () => {
    if (!runId) return;
    try {
      const [{ persons: p }, run] = await Promise.all([
        fetchPersons(runId),
        fetchInferenceRun(runId),
      ]);
      setPersons(p);
      setRunMeta(run);

      // Load video + bboxes from clip
      if (run.clip_id) {
        fetchVideoUrl(run.clip_id).then(({ url }) => setVideoUrl(url)).catch((err) => console.warn("fetchVideoUrl failed:", err));
        fetchExtractions(run.clip_id).then(({ extractions }) => {
          if (extractions.length > 0) fetchFrames(extractions[0].id, 100).then(({ frames: f }) => setFrames(f));
        }).catch((err) => console.warn("fetchBboxes failed:", err));
      }

      // Load bboxes
      fetchBboxes(runId).then(({ bboxes }) => {
        const map = new Map<number, BboxEntry[]>();
        for (const b of bboxes) {
          if (!map.has(b.frame_seq)) map.set(b.frame_seq, []);
          map.get(b.frame_seq)!.push(b);
        }
        setBboxMap(map);
      }).catch(() => {});

      if (p.length > 0) {
        setSelectedPerson(p[0].person_id);
        const [bio, rsk, ins] = await Promise.all([
          fetchBiomechanics(runId, p[0].person_id),
          fetchRisks(runId),
          fetchInsights(runId),
        ]);
        setBiomechanics(bio.frames);
        setRisks(rsk.events);
        setInsights(ins.insights || []);
      }
    } catch (err) {
      console.error("Failed to load results:", err);
    }
  }, [runId]);

  useEffect(() => { loadData(); }, [loadData]);

  const loadPersonData = useCallback(async (pid: number) => {
    if (!runId) return;
    try {
      const [bio, rsk] = await Promise.all([
        fetchBiomechanics(runId, pid),
        fetchRisks(runId, pid),
      ]);
      setBiomechanics(bio.frames);
      setRisks(rsk.events);
    } catch (err) {
      console.warn("Failed to load person data:", err);
    }
  }, [runId]);

  // ── Frame sync ──
  const nearestFrameSeq = useMemo(() => {
    if (frames.length === 0) return 0;
    let best = 0, bestDist = Infinity;
    for (let i = 0; i < frames.length; i++) {
      const dist = Math.abs(frames[i].timestamp_s - videoTime);
      if (dist < bestDist) { bestDist = dist; best = i; }
    }
    return frames[best]?.seq ?? 0;
  }, [frames, videoTime]);

  const currentBboxes = bboxMap.get(nearestFrameSeq) || [];

  // ── Seek video to frame ──
  const seekToFrame = (frameSeq: number) => {
    const frame = frames.find((f) => f.seq === frameSeq);
    if (frame && videoRef.current) {
      videoRef.current.currentTime = frame.timestamp_s;
      videoRef.current.pause();
    }
  };

  const handleGenerateInsights = () => {
    if (!runId) return;
    setInsightEvent({ step: "starting", status: "active", detail: "Generating AI insights..." });
    streamSSE(`/inference/${runId}/insights`, {
      person_ids: [selectedPerson], model: "claude-sonnet-4-6", focus: "acl_risk",
    }, (ev) => {
      setInsightEvent(ev);
      if (ev.status === "done") setTimeout(() => { setInsightEvent(null); loadData(); }, 1000);
    });
  };

  // ── Computed stats ──
  const peakValgus = biomechanics.length > 0 ? Math.max(...biomechanics.map((b) => b.knee_valgus_l ?? 0)) : null;
  const minFlexion = biomechanics.length > 0 ? Math.min(...biomechanics.map((b) => b.knee_flexion_l ?? 90)) : null;
  const highRisks = risks.filter((r) => r.severity === "high").length;
  const riskLevel = highRisks >= 3 ? "HIGH" : highRisks >= 1 ? "MEDIUM" : "LOW";

  if (!runId) {
    return (
      <div style={{ padding: "60px 32px", textAlign: "center" }}>
        <p style={{ fontSize: 14, color: "var(--text-muted)" }}>
          No inference runs yet. Go to Workspace to run an analysis.
        </p>
      </div>
    );
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", height: "calc(100vh - 40px)" }}>
      {/* ── Top: Video Player with Bbox Overlays ── */}
      <div ref={videoContainerRef} style={{ height: 280, flexShrink: 0, background: "#1a1a16", position: "relative", display: "flex", alignItems: "center", justifyContent: "center" }}>
        {videoUrl ? (
          <>
            <video
              ref={videoRef}
              src={videoUrl}
              style={{ maxWidth: "100%", maxHeight: "100%", objectFit: "contain" }}
              preload="auto"
              playsInline
              muted
              onLoadedMetadata={(e) => { setVideoDuration(e.currentTarget.duration); e.currentTarget.pause(); }}
              onTimeUpdate={(e) => setVideoTime(e.currentTarget.currentTime)}
              onPlay={() => setIsPlaying(true)}
              onPause={() => setIsPlaying(false)}
            />
            {/* Frame indicator */}
            <div style={{ position: "absolute", bottom: 8, left: 12, display: "flex", gap: 6, alignItems: "center" }}>
              <span style={{ fontSize: 10, fontFamily: "var(--font-mono)", color: "rgba(255,255,255,0.6)", background: "rgba(0,0,0,0.5)", padding: "2px 6px", borderRadius: 3 }}>
                {videoTime.toFixed(1)}s · F{nearestFrameSeq}
              </span>
            </div>
          </>
        ) : (
          <p style={{ fontSize: 12, color: "#5a5a4e" }}>Loading video...</p>
        )}
      </div>

      {/* Video scrubber */}
      <div style={{ display: "flex", alignItems: "center", gap: 8, padding: "6px 16px", background: "var(--surface)", borderBottom: "1px solid var(--divider)" }}>
        <button onClick={() => { const v = videoRef.current; if (v) { if (v.paused) v.play(); else v.pause(); } }}
          style={ctrlBtnStyle}>
          {isPlaying ? "⏸" : "▶"}
        </button>
        <button onClick={() => { const v = videoRef.current; if (v) { v.currentTime = Math.max(0, v.currentTime - 1/24); v.pause(); } }} style={ctrlBtnStyle}>◀</button>
        <button onClick={() => { const v = videoRef.current; if (v) { v.currentTime = Math.min(v.duration, v.currentTime + 1/24); v.pause(); } }} style={ctrlBtnStyle}>▶</button>
        <input type="range" min={0} max={Math.floor(videoDuration * 100)} value={Math.floor(videoTime * 100)}
          onChange={(e) => { if (videoRef.current) { videoRef.current.currentTime = parseInt(e.target.value) / 100; videoRef.current.pause(); } }}
          style={{ flex: 1, accentColor: "var(--primary)" }} />
        <span style={{ fontSize: 10, fontFamily: "var(--font-mono)", color: "var(--text-muted)", minWidth: 40 }}>
          {videoTime.toFixed(1)}s
        </span>
      </div>

      {/* ── Bottom: Analysis Content ── */}
      <div style={{ flex: 1, overflow: "auto", padding: "20px 28px" }}>
        {/* Header + person selector */}
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: 16 }}>
          <div>
            <h1 style={{ fontSize: 17, fontWeight: 700, color: "var(--text)" }}>Results</h1>
            <p style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 2 }}>
              Run {runId?.slice(0, 8)}{persons.length > 0 && ` · ${persons.length} person${persons.length > 1 ? "s" : ""}`}
            </p>
          </div>
          {persons.length > 0 && (
            <div style={{ display: "flex", gap: 4 }}>
              {persons.map((p) => (
                <button key={p.person_id}
                  onClick={() => { setSelectedPerson(p.person_id); loadPersonData(p.person_id); }}
                  style={{
                    display: "flex", alignItems: "center", gap: 5, padding: "4px 10px",
                    borderRadius: 4, border: "none", cursor: "pointer", fontFamily: "inherit",
                    background: selectedPerson === p.person_id ? "var(--primary-light)" : "var(--hover)",
                    color: selectedPerson === p.person_id ? "var(--primary)" : "var(--text-muted)",
                    fontSize: 11, fontWeight: selectedPerson === p.person_id ? 600 : 400,
                  }}>
                  <span style={{ width: 6, height: 6, borderRadius: "50%", background: p.color || "var(--primary)" }} />
                  {p.label || `P${p.person_id}`}
                </button>
              ))}
            </div>
          )}
        </div>

        {/* View toggle */}
        <div style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 16 }}>
          <div style={{ display: "flex", gap: 2, background: "var(--hover)", borderRadius: 5, padding: 2, width: "fit-content" }}>
            {(["biomechanics", "insights", "compare"] as const).map((v) => (
              <button key={v} onClick={() => setView(v)} style={{
                padding: "5px 14px", borderRadius: 4, border: "none", cursor: "pointer",
                fontSize: 12, fontWeight: view === v ? 600 : 400, fontFamily: "inherit",
                background: view === v ? "var(--surface)" : "transparent",
                color: view === v ? "var(--text)" : "var(--text-muted)",
                boxShadow: view === v ? "0 1px 2px rgba(0,0,0,0.05)" : "none",
              }}>
                {v === "biomechanics" ? "Biomechanics" : v === "insights" ? "AI Insights" : "Compare"}
              </button>
            ))}
          </div>
        </div>

        {/* ── Biomechanics View ── */}
        {view === "biomechanics" && (
          <>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 10, marginBottom: 16 }}>
              {[
                { label: "Risk Level", value: riskLevel, color: riskLevel === "HIGH" ? "var(--danger)" : riskLevel === "MEDIUM" ? "#8a6e14" : "var(--success)" },
                { label: "Peak Valgus", value: peakValgus !== null ? `${peakValgus.toFixed(1)}°` : "—" },
                { label: "Min Flexion", value: minFlexion !== null ? `${minFlexion.toFixed(1)}°` : "—" },
              ].map((s) => (
                <div key={s.label} style={{ background: "var(--surface)", borderRadius: 6, padding: "12px 14px", boxShadow: "0 1px 4px rgba(0,0,0,0.03)" }}>
                  <p style={{ fontSize: 10, color: "var(--text-muted)", marginBottom: 4 }}>{s.label}</p>
                  <p style={{ fontSize: 20, fontWeight: 700, fontFamily: "var(--font-mono)", color: s.color || "var(--text)", lineHeight: 1 }}>{s.value}</p>
                </div>
              ))}
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 280px", gap: 16 }}>
              <div>
                {biomechanics.length > 0 && (() => {
                  const peak = biomechanics.reduce((best, b) => (b.knee_valgus_l ?? 0) > (best.knee_valgus_l ?? 0) ? b : best, biomechanics[0]);
                  const metrics = [
                    { name: "L Knee Valgus", val: peak.knee_valgus_l, thresh: 12, above: true },
                    { name: "R Knee Valgus", val: peak.knee_valgus_r, thresh: 12, above: true },
                    { name: "L Knee Flexion", val: minFlexion, thresh: 30, above: false },
                    { name: "Hip Abduction L", val: peak.hip_abduction_l, thresh: 25, above: true },
                    { name: "Trunk Lat Flex", val: peak.trunk_lateral_flexion, thresh: 15, above: true },
                  ];
                  return (
                    <div style={{ background: "var(--surface)", borderRadius: 6, overflow: "hidden", boxShadow: "0 1px 4px rgba(0,0,0,0.03)", marginBottom: 16 }}>
                      <div style={{ padding: "10px 14px" }}>
                        <span style={{ fontSize: 10, fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.04em" }}>
                          Joint Metrics — Peak Risk Frame
                        </span>
                      </div>
                      {metrics.map((m) => {
                        const isRisk = m.val !== null && m.val !== undefined && (m.above ? m.val > m.thresh : m.val < m.thresh);
                        return (
                          <div key={m.name} style={{ display: "flex", alignItems: "center", padding: "8px 14px", borderTop: "1px solid var(--divider)", background: isRisk ? "var(--danger-light)" : "transparent" }}>
                            <span style={{ flex: 1, fontSize: 12, fontWeight: isRisk ? 500 : 400, color: isRisk ? "var(--text)" : "var(--text-secondary)" }}>{m.name}</span>
                            <span style={{ fontSize: 12, fontFamily: "var(--font-mono)", fontWeight: isRisk ? 600 : 400, color: isRisk ? "var(--danger)" : "var(--text)", width: 55, textAlign: "right" }}>
                              {m.val !== null && m.val !== undefined ? `${m.val.toFixed(1)}°` : "—"}
                            </span>
                            <span style={{ fontSize: 11, fontFamily: "var(--font-mono)", color: "var(--text-muted)", width: 50, textAlign: "right" }}>{m.thresh}°</span>
                          </div>
                        );
                      })}
                    </div>
                  );
                })()}
                <Sparkline data={biomechanics.map((b) => b.knee_valgus_l ?? 0)} threshold={12} label="L Knee Valgus" thresholdLabel="threshold 12°" />
                <Sparkline data={biomechanics.map((b) => b.knee_flexion_l ?? 0)} threshold={30} label="L Knee Flexion" thresholdLabel="threshold 30°" dangerBelow />
              </div>

              {/* Clickable risk events → seek video */}
              <div>
                <p style={{ fontSize: 10, fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.04em", marginBottom: 8 }}>
                  Risk Events ({risks.length})
                </p>
                {risks.length === 0 ? (
                  <p style={{ fontSize: 11, color: "var(--text-muted)" }}>No risk events detected.</p>
                ) : (
                  <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                    {risks.map((ev, i) => (
                      <button key={i} onClick={() => seekToFrame(ev.frame_seq)}
                        style={{
                          background: nearestFrameSeq === ev.frame_seq ? "var(--primary-light)" : "var(--surface)",
                          borderRadius: 6, padding: "10px 12px", boxShadow: "0 1px 4px rgba(0,0,0,0.03)",
                          border: nearestFrameSeq === ev.frame_seq ? "1px solid var(--primary)" : "1px solid transparent",
                          cursor: "pointer", textAlign: "left", fontFamily: "inherit", width: "100%",
                          transition: "all 0.15s",
                        }}>
                        <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 3 }}>
                          <span style={{ fontSize: 10, fontFamily: "var(--font-mono)", fontWeight: 600, color: "var(--text-muted)" }}>F{ev.frame_seq}</span>
                          <span style={{
                            fontSize: 9, fontWeight: 600, textTransform: "uppercase", padding: "1px 5px", borderRadius: 3,
                            background: ev.severity === "high" ? "var(--danger-light)" : "var(--hover)",
                            color: ev.severity === "high" ? "var(--danger)" : "var(--text-muted)",
                          }}>{ev.severity}</span>
                        </div>
                        <p style={{ fontSize: 12, fontWeight: 500, color: "var(--text)", margin: 0 }}>{ev.event_type.replace(/_/g, " ")}</p>
                        <p style={{ fontSize: 11, color: "var(--text-muted)", marginTop: 1 }}>{ev.description}</p>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </>
        )}

        {/* ── AI Insights View ── */}
        {view === "insights" && (
          <>
            <button onClick={handleGenerateInsights} disabled={insightEvent?.status === "active"}
              style={{
                padding: "8px 20px", borderRadius: 5, border: "none", marginBottom: 16,
                background: "var(--primary)", color: "#fff", fontSize: 12, fontWeight: 600,
                cursor: "pointer", fontFamily: "inherit",
                opacity: insightEvent?.status === "active" ? 0.6 : 1,
              }}>
              {insightEvent?.status === "active" ? "Generating..." : "Generate AI Insights"}
            </button>
            <SSEProgress event={insightEvent} />

            {insights.length === 0 ? (
              <p style={{ fontSize: 12, color: "var(--text-muted)", padding: "20px 0" }}>
                No insights yet. Click Generate to analyze biomechanics data with Claude.
              </p>
            ) : (
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                {insights.map((ins) => (
                  <div key={ins.id}>
                    {ins.movement_summary && <InsightCard color="var(--primary)" label="Movement Summary" text={ins.movement_summary} />}
                    {ins.risk_assessment && <InsightCard color="var(--danger)" label="Risk Assessment" text={ins.risk_assessment} />}
                    {ins.shoe_interaction_notes && <InsightCard color="#8a6e14" label="Shoe Interaction — ASICS" text={ins.shoe_interaction_notes} />}
                    {ins.training_recommendations && <InsightCard color="var(--success)" label="Training Recommendations" text={ins.training_recommendations} />}
                    {ins.key_moments && ins.key_moments.length > 0 && (
                      <div style={{ background: "var(--surface)", borderRadius: 6, padding: "12px 14px", marginTop: 8, boxShadow: "0 1px 4px rgba(0,0,0,0.03)" }}>
                        <p style={{ fontSize: 10, fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.04em", marginBottom: 6 }}>Key Moments — Click to view</p>
                        {ins.key_moments.map((km, i) => (
                          <button key={i} onClick={() => seekToFrame(km.frame)}
                            style={{
                              display: "flex", gap: 8, padding: "6px 8px", width: "100%",
                              fontSize: 11, textAlign: "left", fontFamily: "inherit",
                              background: nearestFrameSeq === km.frame ? "var(--primary-light)" : "transparent",
                              border: nearestFrameSeq === km.frame ? "1px solid var(--primary)" : "1px solid transparent",
                              borderRadius: 4, cursor: "pointer", transition: "all 0.15s",
                            }}>
                            <span style={{ fontFamily: "var(--font-mono)", fontWeight: 600, color: km.severity === "high" ? "var(--danger)" : "var(--text-muted)", flexShrink: 0 }}>F{km.frame}</span>
                            <span style={{ color: "var(--text)" }}>{km.description}</span>
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </>
        )}

        {/* ── Compare View ── */}
        {view === "compare" && runMeta && (
          <ComparePanel
            runId={runId!}
            clipId={runMeta.clip_id}
            persons={persons}
            currentFrame={nearestFrameSeq}
            onSeekToFrame={seekToFrame}
          />
        )}
      </div>
    </div>
  );
}

function InsightCard({ color, label, text }: { color: string; label: string; text: string }) {
  return (
    <div style={{
      background: "var(--surface)", borderRadius: 6, padding: "14px 16px", marginBottom: 8,
      borderLeft: `3px solid ${color}`, boxShadow: "0 1px 4px rgba(0,0,0,0.03)",
    }}>
      <p style={{ fontSize: 10, fontWeight: 600, color, textTransform: "uppercase", letterSpacing: "0.04em", marginBottom: 6 }}>{label}</p>
      <p style={{ fontSize: 12, color: "var(--text)", lineHeight: 1.65 }}>{text}</p>
    </div>
  );
}

