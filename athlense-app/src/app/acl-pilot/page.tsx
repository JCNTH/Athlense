"use client";

import { useEffect, useRef, useState, useCallback } from "react";
import {
  fetchAclPilotRuns,
  fetchAclPilotBiomechanics,
  fetchAclPilotRisks,
  fetchAclPilotTracking,
  aclPilotImageUrl,
  aclPilotVideoUrl,
  aclPilotRenderedVideoUrl,
  detectPersons,
  localVideoUrl,
  fetchClips,
  fetchVideoUrl,
  fetchAclPilotFrames,
  aclFrameArtifactUrl,
  streamAnalysis,
  type AclPilotRun,
  type BiomechanicsFrame,
  type RiskEvent,
  type DetectedPerson,
  type SSEPayload,
  type Clip,
  type PersonBiomechanics,
  type TrackingEntry,
  type AclStageFrame,
} from "@/lib/api";
import { SSEProgress } from "@/components/SSEProgress";
import { Sparkline } from "@/components/Sparkline";
import { ctrlBtnStyle } from "@/lib/styles";

const PERSON_COLORS = ["#0077cc", "#cc5500", "#7b2d8b", "#2d8b4e", "#8b6b2d", "#2d6b8b"] as const;
const PLAYER_COLORS = PERSON_COLORS;
const PLAYER_LABELS = ["Player A", "Player B"] as const;

const FIT_COLORS: Record<string, string> = {
  usable: "var(--success)",
  limited: "#8a6e14",
  poor: "var(--danger)",
};

type Mode = "library" | "results";

export default function AnalyzePage() {
  const [mode, setMode] = useState<Mode>("library");

  // ── Library mode state ──
  const [clips, setClips] = useState<Clip[]>([]);
  const [localVideos, setLocalVideos] = useState<string[]>([]);
  const [selectedVideo, setSelectedVideo] = useState<string>(""); // path/identifier sent to backend
  const [videoSrc, setVideoSrc] = useState<string>(""); // actual playable URL for the <video> tag
  const [detections, setDetections] = useState<DetectedPerson[]>([]);
  const [detecting, setDetecting] = useState(false);
  const [selectedPlayers, setSelectedPlayers] = useState<DetectedPerson[]>([]);
  const [detectFrame, setDetectFrame] = useState(0);
  const [detectionImgSize, setDetectionImgSize] = useState({ w: 1, h: 1 });

  const [analyzeEvent, setAnalyzeEvent] = useState<SSEPayload | null>(null);
  const [numFrames, setNumFrames] = useState(30);

  const detectVideoRef = useRef<HTMLVideoElement>(null);
  const detectContainerRef = useRef<HTMLDivElement>(null);

  // ── Results mode state ──
  const [runs, setRuns] = useState<AclPilotRun[]>([]);
  const [outputDir, setOutputDir] = useState("");
  const [selected, setSelected] = useState<AclPilotRun | null>(null);
  const [personsBio, setPersonsBio] = useState<PersonBiomechanics[]>([]);
  const [risks, setRisks] = useState<RiskEvent[]>([]);
  const [tracking, setTracking] = useState<TrackingEntry[]>([]);
  const [trackingFps, setTrackingFps] = useState(30);
  const [loading, setLoading] = useState(true);

  // Per-frame pipeline artifacts for the gallery
  const [stageFrames, setStageFrames] = useState<AclStageFrame[]>([]);
  const [stageTab, setStageTab] = useState<"all" | "input" | "yolo" | "mask_overlay" | "mesh" | "side_by_side">("all");

  const videoRef = useRef<HTMLVideoElement>(null);
  const videoContainerRef = useRef<HTMLDivElement>(null);

  const [videoTime, setVideoTime] = useState(0);
  const [videoDuration, setVideoDuration] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [videoMode, setVideoMode] = useState<"source" | "rendered">("source");

  // ── Load clips + runs on mount ──
  useEffect(() => {
    fetchClips().then(({ clips: c }) => setClips(c)).catch(() => {});
    fetchAclPilotRuns()
      .then(({ runs: r, output_dir }) => {
        setRuns(r);
        setOutputDir(output_dir);
        if (r.length > 0) {
          setSelected(r[0]);
        }
      })
      .catch(() => {})
      .finally(() => setLoading(false));
  }, []);

  // ── Load biomechanics + risks when run changes ──
  useEffect(() => {
    if (!selected) return;
    setPersonsBio([]);
    setRisks([]);
    setTracking([]);
    setStageFrames([]);

    // Fetch tracking data
    fetchAclPilotTracking(selected.clip_name)
      .then((t) => { setTracking(t.tracking); setTrackingFps(t.fps || 30); })
      .catch(() => {});

    // Fetch per-frame pipeline artifacts (only populated for merged-pipeline runs)
    fetchAclPilotFrames(selected.clip_name)
      .then((r) => setStageFrames(r.frames || []))
      .catch(() => setStageFrames([]));

    Promise.all([
      fetchAclPilotBiomechanics(selected.clip_name).catch(() => ({ persons: [] as PersonBiomechanics[], thresholds: {} })),
      fetchAclPilotRisks(selected.clip_name).catch(() => ({ events: [] as unknown[] })),
    ]).then(([bio, rsk]) => {
      setPersonsBio(bio.persons ?? []);
      // ACL pilot returns {frame_idx, person_idx, severity, reasons[]} — normalize to RiskEvent shape
      setRisks((rsk.events as unknown[]).map((raw: unknown) => {
        const ev = raw as Record<string, unknown>;
        if (ev.event_type) return ev as unknown as RiskEvent;
        const reasons = (ev.reasons as string[]) ?? [];
        return {
          frame_seq: (ev.frame_idx as number) ?? 0,
          person_id: (ev.person_idx as number) ?? 0,
          event_type: reasons[0]?.split("=")[0] ?? "risk",
          severity: (ev.severity as string) ?? "low",
          description: reasons.join(", "),
          metric_name: reasons[0]?.split("=")[0] ?? "",
          metric_value: parseFloat(reasons[0]?.split("=")[1] ?? "0"),
          threshold: 0,
        };
      }));
    });

    // Default to rendered video view if available
    if (selected.has_rendered_video) {
      setVideoMode("rendered");
    } else {
      setVideoMode("source");
    }
  }, [selected]);

  // ── Frame sequence helper (for display) ──
  const currentFrameSeq = useCallback(() => {
    if (!selected?.window_frames) return 0;
    const [start, end] = selected.window_frames.split(":").map(Number);
    const fps = 30;
    const frame = start + Math.round(videoTime * fps);
    return Math.max(start, Math.min(end, frame));
  }, [videoTime, selected]);

  // ── Map current video time → nearest processed stage frame ──
  const currentStageFrame = (): AclStageFrame | null => {
    if (stageFrames.length === 0) return null;
    const fps = trackingFps || 30;
    const targetSeq = Math.round(videoTime * fps);
    let best = stageFrames[0];
    let bestDist = Math.abs(best.seq - targetSeq);
    for (const f of stageFrames) {
      const d = Math.abs(f.seq - targetSeq);
      if (d < bestDist) { best = f; bestDist = d; }
    }
    return best;
  };

  // ── Get tracked bboxes for current video time ──
  const currentTrackingBboxes = useCallback((): TrackingEntry[] => {
    if (tracking.length === 0) return [];
    // Find the closest frame_idx to current video time
    const currentTs = videoTime;
    // Group by frame_idx, find closest timestamp
    const frameIndices = [...new Set(tracking.map((t) => t.frame_idx))];
    let bestFrame = frameIndices[0];
    let bestDist = Infinity;
    for (const fi of frameIndices) {
      const entry = tracking.find((t) => t.frame_idx === fi);
      if (entry) {
        const dist = Math.abs(entry.timestamp_s - currentTs);
        if (dist < bestDist) { bestDist = dist; bestFrame = fi; }
      }
    }
    return tracking.filter((t) => t.frame_idx === bestFrame);
  }, [tracking, videoTime]);

  // ── Detection: run YOLO on current frame ──
  const handleDetect = async () => {
    if (!selectedVideo) return;
    setDetecting(true);
    setDetections([]);
    setSelectedPlayers([]);
    try {
      const v = detectVideoRef.current;
      const frameNum = v ? Math.round(v.currentTime * (v.duration > 0 ? 30 : 1)) : 0;
      setDetectFrame(frameNum);
      const result = await detectPersons(selectedVideo, frameNum);
      setDetections(result.detections);
      setDetectionImgSize({ w: result.img_w, h: result.img_h });
    } catch (err) {
      console.error("Detection failed:", err);
    } finally {
      setDetecting(false);
    }
  };

  // ── Click-to-select (FIFO, max 2) ──
  const togglePlayer = (det: DetectedPerson) => {
    setSelectedPlayers((prev) => {
      const exists = prev.findIndex((p) => p.person_idx === det.person_idx);
      if (exists >= 0) {
        return prev.filter((_, i) => i !== exists);
      }
      if (prev.length >= 2) {
        return [...prev.slice(1), det]; // FIFO: drop first, add new
      }
      return [...prev, det];
    });
  };

  const getPlayerIndex = (det: DetectedPerson): number => {
    return selectedPlayers.findIndex((p) => p.person_idx === det.person_idx);
  };

  // ── Run SAM3D Analysis with selected bboxes ──
  const handleAnalyze = () => {
    if (!selectedVideo || selectedPlayers.length === 0) return;
    setAnalyzeEvent({ step: "starting", status: "active", detail: "Connecting...", pct: 0 });

    const bboxes = selectedPlayers.map((p) => p.bbox);
    // detectFrame is the frame (original-video coords) the user paused on
    // when they clicked "Detect Players". We pass it as the SAM 2 anchor so
    // the video predictor seeds from the exact frame the user clicked.
    streamAnalysis(
      selectedVideo,
      bboxes,
      numFrames,
      (ev) => {
        setAnalyzeEvent(ev);
        if (ev.step === "complete" && ev.status === "done" && ev.data?.clip_name) {
          const clipName = ev.data.clip_name as string;
          fetchAclPilotRuns()
            .then(({ runs: r, output_dir }) => {
              setRuns(r);
              setOutputDir(output_dir);
              const newRun = r.find((run) => run.clip_name === clipName);
              if (newRun) {
                setSelected(newRun);
                setMode("results");
                setVideoMode("rendered");
              }
            })
            .catch(() => {});
        }
      },
      { anchorFrame: detectFrame, useSam2Video: true, ablation: false },
    );
  };

  // ── Bbox overlay rendering (detection mode) ──
  const renderBboxOverlays = () => {
    const video = detectVideoRef.current;
    const container = detectContainerRef.current;
    if (!video || !container || detections.length === 0) return null;

    const frameW = detectionImgSize.w || video.videoWidth || 1;
    const frameH = detectionImgSize.h || video.videoHeight || 1;

    // Get the video element's actual position within the container
    const containerRect = container.getBoundingClientRect();
    const videoRect = video.getBoundingClientRect();

    // The video element's position relative to the container
    const offsetX = videoRect.left - containerRect.left;
    const offsetY = videoRect.top - containerRect.top;

    // The video element's rendered size (the <video> tag itself)
    const videoElW = videoRect.width;
    const videoElH = videoRect.height;

    // With objectFit:contain, the actual video content may be letterboxed
    // inside the element. Compute the actual content area.
    const videoAspect = frameW / frameH;
    const elAspect = videoElW / videoElH;

    let contentW: number, contentH: number, contentOffX: number, contentOffY: number;
    if (videoAspect > elAspect) {
      contentW = videoElW;
      contentH = videoElW / videoAspect;
      contentOffX = 0;
      contentOffY = (videoElH - contentH) / 2;
    } else {
      contentH = videoElH;
      contentW = videoElH * videoAspect;
      contentOffX = (videoElW - contentW) / 2;
      contentOffY = 0;
    }

    const totalOffX = offsetX + contentOffX;
    const totalOffY = offsetY + contentOffY;
    const scaleX = contentW / frameW;
    const scaleY = contentH / frameH;

    return detections.map((det) => {
      const [x1, y1, x2, y2] = det.bbox;
      const pidx = getPlayerIndex(det);
      const isSelected = pidx >= 0;
      const color = isSelected ? PLAYER_COLORS[pidx] : "rgba(255,255,255,0.6)";

      return (
        <div
          key={det.person_idx}
          onClick={() => togglePlayer(det)}
          style={{
            position: "absolute",
            left: totalOffX + x1 * scaleX,
            top: totalOffY + y1 * scaleY,
            width: (x2 - x1) * scaleX,
            height: (y2 - y1) * scaleY,
            border: `${isSelected ? 2.5 : 1.5}px solid ${color}`,
            borderRadius: 2,
            cursor: "pointer",
            transition: "all 0.15s",
            background: isSelected ? `${color}15` : "transparent",
          }}
        >
          <span style={{
            position: "absolute", top: -18, left: 0,
            fontSize: 10, fontWeight: 700, padding: "1px 6px", borderRadius: 2,
            background: isSelected ? color : "rgba(0,0,0,0.5)",
            color: "#fff", whiteSpace: "nowrap",
          }}>
            {isSelected ? PLAYER_LABELS[pidx] : `Person ${det.person_idx}`}
            {` ${(det.confidence * 100).toFixed(0)}%`}
          </span>
        </div>
      );
    });
  };

  const frameSeq = currentFrameSeq();

  if (loading) {
    return (
      <div style={{ padding: "60px 32px", textAlign: "center", color: "var(--text-muted)", fontSize: 13 }}>
        Loading…
      </div>
    );
  }

  return (
    <div style={{ display: "flex", height: "calc(100vh - 40px)", overflow: "hidden" }}>
      {/* ── Sidebar ── */}
      <div style={{
        width: 220, flexShrink: 0, borderRight: "1px solid var(--divider)",
        overflow: "auto", background: "var(--surface)", display: "flex", flexDirection: "column",
      }}>
        {/* Mode toggle */}
        <div style={{ display: "flex", gap: 2, padding: "8px 10px", borderBottom: "1px solid var(--divider)" }}>
          {(["library", "results"] as const).map((m) => (
            <button key={m} onClick={() => setMode(m)} style={{
              flex: 1, padding: "5px 0", borderRadius: 4, border: "none", cursor: "pointer",
              fontSize: 11, fontWeight: mode === m ? 600 : 400, fontFamily: "inherit",
              background: mode === m ? "var(--text)" : "transparent",
              color: mode === m ? "var(--surface)" : "var(--text-muted)",
            }}>
              {m === "library" ? "Select Video" : `Results (${runs.length})`}
            </button>
          ))}
        </div>

        {mode === "library" ? (
          <div style={{ padding: "10px 12px", display: "flex", flexDirection: "column", gap: 8 }}>
            <p style={{ fontSize: 10, fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.04em" }}>
              Video Source
            </p>

            {/* Uploaded clips from Supabase */}
            {clips.length > 0 && (
              <>
                <p style={{ fontSize: 10, color: "var(--text-muted)" }}>Uploaded clips</p>
                {clips.map((c) => (
                  <button
                    key={c.clip_id}
                    onClick={() => {
                      setSelectedVideo(c.clip_id);
                      setDetections([]);
                      setSelectedPlayers([]);
                      fetchVideoUrl(c.clip_id)
                        .then(({ url }) => setVideoSrc(url))
                        .catch(() => setVideoSrc(""));
                    }}
                    style={{
                      display: "block", width: "100%", padding: "6px 8px", textAlign: "left",
                      fontFamily: "inherit", border: "none", cursor: "pointer", borderRadius: 4,
                      background: selectedVideo === c.clip_id ? "var(--hover)" : "transparent",
                      fontSize: 11, color: "var(--text)",
                    }}
                  >
                    {c.filename}
                  </button>
                ))}
              </>
            )}

            {/* Local video path input */}
            <p style={{ fontSize: 10, color: "var(--text-muted)", marginTop: 4 }}>Or enter local path</p>
            <input
              placeholder="/path/to/video.mp4"
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  const val = (e.target as HTMLInputElement).value.trim();
                  if (val) {
                    setSelectedVideo(val);
                    setDetections([]);
                    setSelectedPlayers([]);
                    if (val.startsWith("/")) {
                      setVideoSrc(localVideoUrl(val));
                    } else if (val.startsWith("http")) {
                      setVideoSrc(val);
                    } else {
                      setVideoSrc(aclPilotVideoUrl(val));
                    }
                  }
                }
              }}
              style={{
                width: "100%", fontSize: 11, padding: "6px 8px", borderRadius: 4,
                border: "1px solid var(--divider)", background: "var(--bg)", color: "var(--text)",
                fontFamily: "var(--font-mono)",
              }}
            />

            <button
              onClick={handleDetect}
              disabled={!selectedVideo || detecting}
              style={{
                width: "100%", padding: "8px 0", borderRadius: 5, border: "none",
                background: detecting ? "var(--text-muted)" : "var(--primary)",
                color: "#fff", fontSize: 12, fontWeight: 600, cursor: "pointer",
                fontFamily: "inherit", opacity: !selectedVideo ? 0.4 : 1,
              }}
            >
              {detecting ? "Detecting…" : "Detect Players"}
            </button>

            {selectedPlayers.length > 0 && (
              <div style={{ padding: "8px 0" }}>
                <p style={{ fontSize: 10, fontWeight: 600, color: "var(--text-muted)", marginBottom: 6, textTransform: "uppercase" }}>
                  Selected ({selectedPlayers.length}/2)
                </p>
                {selectedPlayers.map((p, i) => (
                  <div key={p.person_idx} style={{
                    display: "flex", alignItems: "center", gap: 6, padding: "4px 0",
                  }}>
                    <span style={{
                      width: 8, height: 8, borderRadius: "50%",
                      background: PLAYER_COLORS[i], flexShrink: 0,
                    }} />
                    <span style={{ fontSize: 11, color: "var(--text)" }}>
                      {PLAYER_LABELS[i]} — bbox [{p.bbox.map((v) => Math.round(v)).join(", ")}]
                    </span>
                  </div>
                ))}

                {/* Frames input */}
                <div style={{ marginTop: 8 }}>
                  <p style={{ fontSize: 10, color: "var(--text-muted)", marginBottom: 4 }}>Frames</p>
                  <input
                    type="number"
                    value={numFrames}
                    onChange={(e) => setNumFrames(parseInt(e.target.value) || 30)}
                    style={{
                      width: "100%", fontSize: 11, padding: "5px 8px", borderRadius: 4,
                      border: "1px solid var(--divider)", background: "var(--bg)", color: "var(--text)",
                      fontFamily: "var(--font-mono)",
                    }}
                  />
                </div>

                {/* Run Analysis button */}
                <button
                  onClick={handleAnalyze}
                  disabled={analyzeEvent?.status === "active"}
                  style={{
                    width: "100%", padding: "9px 0", borderRadius: 5, border: "none", marginTop: 8,
                    background: analyzeEvent?.status === "active" ? "var(--text-muted)" : "var(--primary)",
                    color: "#fff", fontSize: 12, fontWeight: 600, cursor: "pointer", fontFamily: "inherit",
                  }}
                >
                  {analyzeEvent?.status === "active" ? "Analyzing..." : "Run Analysis →"}
                </button>

                <SSEProgress event={analyzeEvent} />
              </div>
            )}
          </div>
        ) : (
          /* Results list */
          <>
            <div style={{ padding: "10px 14px 6px" }}>
              <p style={{ fontSize: 10, fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.04em" }}>
                Analyzed Clips
              </p>
            </div>
            {runs.map((run) => (
              <button
                key={run.clip_name}
                onClick={() => { setSelected(run); setVideoTime(0); }}
                style={{
                  display: "block", width: "100%", padding: "10px 14px", textAlign: "left",
                  fontFamily: "inherit", border: "none", cursor: "pointer",
                  background: selected?.clip_name === run.clip_name ? "var(--hover)" : "transparent",
                  borderLeft: selected?.clip_name === run.clip_name ? "2px solid var(--primary)" : "2px solid transparent",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 2 }}>
                  <span style={{
                    fontSize: 9, fontWeight: 700, textTransform: "uppercase", padding: "1px 5px",
                    borderRadius: 3, background: "var(--hover)",
                    color: FIT_COLORS[run.fit_quality] ?? "var(--text-muted)",
                  }}>{run.fit_quality}</span>
                </div>
                <p style={{ fontSize: 12, fontWeight: 500, color: "var(--text)", margin: 0, lineHeight: 1.3 }}>
                  {run.clip_name.replace(/_/g, " ")}
                </p>
              </button>
            ))}
          </>
        )}
      </div>

      {/* ── Main content ── */}
      <div style={{ flex: 1, display: "flex", flexDirection: "column", overflow: "hidden" }}>
        {mode === "library" ? (
          /* ── Detection / Selection view ── */
          <>
            <div style={{
              display: "flex", alignItems: "center", gap: 8, padding: "8px 16px",
              background: "#111110", borderBottom: "1px solid rgba(255,255,255,0.08)",
            }}>
              <span style={{ fontSize: 11, color: "rgba(255,255,255,0.5)" }}>
                {detections.length > 0
                  ? `${detections.length} people detected — click up to 2 to select`
                  : selectedVideo
                    ? "Pause video on the frame of interest, then click Detect Players"
                    : "Select a video from the sidebar"}
              </span>
            </div>

            <div
              ref={detectContainerRef}
              style={{
                flex: 1, background: "#1a1a16", position: "relative",
                display: "flex", alignItems: "center", justifyContent: "center",
              }}
            >
              {videoSrc ? (
                <>
                  <video
                    ref={detectVideoRef}
                    src={videoSrc}
                    style={{ maxWidth: "100%", maxHeight: "100%", objectFit: "contain" }}
                    preload="auto"
                    playsInline
                    muted
                    controls
                  />
                  {renderBboxOverlays()}
                </>
              ) : (
                <p style={{ fontSize: 13, color: "rgba(255,255,255,0.3)" }}>
                  {selectedVideo ? "Loading video..." : "No video selected"}
                </p>
              )}
            </div>
          </>
        ) : selected ? (
          /* ── Results view (existing ACL pilot viewer) ── */
          <>
            {/* Pipeline header — unified view. Default shows the SAM 3D
                mesh overlay (the actual pipeline output); user can flip to the
                raw source for reference. The standalone /stages gallery is
                gone — merged flow renders masks + meshes together into one
                overlay, no second tab needed. */}
            <div style={{
              display: "flex", alignItems: "center", gap: 10, padding: "6px 14px",
              background: "#111110", borderBottom: "1px solid rgba(255,255,255,0.08)",
            }}>
              <span style={{
                fontSize: 10, fontWeight: 700, color: "#fff", letterSpacing: "0.04em",
                textTransform: "uppercase",
              }}>Pipeline</span>
              <span style={{
                fontSize: 10, fontFamily: "var(--font-mono)", color: "rgba(255,255,255,0.45)",
              }}>
                YOLO11 bbox · SAM 2 video track · SAM 3D-Body (masked)
              </span>
              <div style={{ marginLeft: "auto", display: "flex", gap: 2 }}>
                {(["rendered", "source"] as const).map((vm) => {
                  const disabled = vm === "rendered" && !selected.has_rendered_video;
                  const label = vm === "rendered" ? "Mesh overlay" : "Source";
                  return (
                    <button
                      key={vm}
                      disabled={disabled}
                      onClick={() => setVideoMode(vm)}
                      style={{
                        fontSize: 10, fontWeight: videoMode === vm ? 700 : 400, fontFamily: "inherit",
                        padding: "3px 10px", borderRadius: 4, border: "none",
                        cursor: disabled ? "not-allowed" : "pointer",
                        background: videoMode === vm ? "rgba(255,255,255,0.15)" : "transparent",
                        color: disabled ? "rgba(255,255,255,0.2)" : videoMode === vm ? "#fff" : "rgba(255,255,255,0.5)",
                      }}
                    >
                      {label}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Unified video player — single <video> element swaps src based on videoMode.
                The `key` on the video forces React to remount when switching sources so
                the browser cleanly reloads. Both modes share videoRef → scrubber, play
                controls, and timecode work for either view.
                When a specific stage tab is active (not "all"), the stage's per-frame
                image overlays the video at the current scrub position — the <video>
                stays mounted so the scrubber keeps working. */}
            <div
              ref={videoContainerRef}
              style={{
                height: 320, flexShrink: 0, background: "#1a1a16",
                position: "relative", display: "flex", alignItems: "center", justifyContent: "center",
              }}
            >
              {(() => {
                const stageOverlayKey: Record<typeof stageTab, keyof AclStageFrame["urls"] | null> = {
                  all: null,
                  input: "input",
                  yolo: "yolo",
                  mask_overlay: "mask_overlay",
                  mesh: "mesh",
                  side_by_side: "side_by_side",
                };
                const activeKey = stageOverlayKey[stageTab];
                const cur = activeKey ? currentStageFrame() : null;
                const raw = cur && activeKey ? cur.urls[activeKey] : null;
                const imgSrc = typeof raw === "string" ? aclFrameArtifactUrl(raw) : null;
                const showImage = stageTab !== "all" && imgSrc !== null;
                return (
                  <>
                    <video
                      key={`${selected.clip_name}-${videoMode}`}
                      ref={videoRef}
                      src={
                        videoMode === "source"
                          ? aclPilotVideoUrl(selected.clip_name)
                          : aclPilotRenderedVideoUrl(selected.clip_name)
                      }
                      style={{
                        maxWidth: "100%", maxHeight: "100%", objectFit: "contain",
                        display: showImage ? "none" : "block",
                      }}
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
                    {showImage && imgSrc && (
                      // eslint-disable-next-line @next/next/no-img-element
                      <img
                        src={imgSrc}
                        alt={`stage ${stageTab} frame ${cur?.seq}`}
                        style={{ maxWidth: "100%", maxHeight: "100%", objectFit: "contain" }}
                      />
                    )}
                  </>
                );
              })()}

              {/* Source-only: live-tracked bbox overlays */}
              {videoMode === "source" && (() => {
                const bbs = currentTrackingBboxes();
                if (bbs.length === 0 || !videoRef.current) return null;
                const vid = videoRef.current;
                const natW = vid.videoWidth || 640;
                const natH = vid.videoHeight || 360;
                const dispW = vid.clientWidth;
                const dispH = vid.clientHeight;
                const scale = Math.min(dispW / natW, dispH / natH);
                const offX = (dispW - natW * scale) / 2;
                const offY = (dispH - natH * scale) / 2;
                return bbs.map((t) => {
                  const [x1, y1, x2, y2] = t.bbox;
                  const color = PERSON_COLORS[t.person_idx % PERSON_COLORS.length];
                  return (
                    <div key={`${t.frame_idx}-${t.person_idx}`} style={{
                      position: "absolute",
                      left: offX + x1 * scale,
                      top: offY + y1 * scale,
                      width: (x2 - x1) * scale,
                      height: (y2 - y1) * scale,
                      border: `2px solid ${color}`,
                      borderRadius: 2,
                      pointerEvents: "none",
                    }}>
                      <span style={{
                        position: "absolute", top: -18, left: -1,
                        fontSize: 10, fontWeight: 700, fontFamily: "var(--font-mono)",
                        color: "#fff", background: color,
                        padding: "1px 5px", borderRadius: "3px 3px 0 0",
                      }}>P{t.person_idx}</span>
                    </div>
                  );
                });
              })()}

              {/* Rendered-only: person legend chip */}
              {videoMode === "rendered" && selected.num_persons > 0 && (
                <div style={{
                  position: "absolute", top: 8, right: 12,
                  display: "flex", gap: 6, alignItems: "center",
                  background: "rgba(0,0,0,0.6)", padding: "4px 8px", borderRadius: 4,
                }}>
                  {Array.from({ length: selected.num_persons }, (_, pi) => (
                    <span key={pi} style={{
                      fontSize: 10, fontWeight: 700, fontFamily: "var(--font-mono)",
                      color: PERSON_COLORS[pi % PERSON_COLORS.length],
                    }}>P{pi}</span>
                  ))}
                </div>
              )}

              {/* Timecode + fit-quality: shown for BOTH modes now */}
              <div style={{ position: "absolute", bottom: 8, left: 12, display: "flex", gap: 6, alignItems: "center" }}>
                <span style={{
                  fontSize: 10, fontFamily: "var(--font-mono)", color: "rgba(255,255,255,0.7)",
                  background: "rgba(0,0,0,0.5)", padding: "2px 6px", borderRadius: 3,
                }}>
                  {videoTime.toFixed(2)}s · F{frameSeq}
                </span>
                <span style={{
                  fontSize: 9, fontWeight: 700, padding: "1px 6px", borderRadius: 3,
                  background: "rgba(0,0,0,0.5)", color: FIT_COLORS[selected.fit_quality] ?? "var(--text-muted)",
                }}>
                  {selected.fit_quality.toUpperCase()}
                </span>
              </div>
            </div>

            {/* Scrubber — works for BOTH modes now (shared videoRef) */}
            <div style={{
              display: "flex", alignItems: "center", gap: 8, padding: "6px 16px",
              background: "var(--surface)", borderBottom: "1px solid var(--divider)",
            }}>
              <button onClick={() => {
                const v = videoRef.current;
                if (v) { if (v.paused) v.play(); else v.pause(); }
              }} style={ctrlBtnStyle}>
                {isPlaying ? "⏸" : "▶"}
              </button>
              <button onClick={() => {
                const v = videoRef.current;
                if (v) { v.currentTime = Math.max(0, v.currentTime - 1 / 30); v.pause(); }
              }} style={ctrlBtnStyle}>◀</button>
              <button onClick={() => {
                const v = videoRef.current;
                if (v) { v.currentTime = Math.min(v.duration, v.currentTime + 1 / 30); v.pause(); }
              }} style={ctrlBtnStyle}>▶</button>
              <input
                type="range" min={0} max={Math.floor(videoDuration * 100)} value={Math.floor(videoTime * 100)}
                onChange={(e) => {
                  if (videoRef.current) {
                    videoRef.current.currentTime = parseInt(e.target.value) / 100;
                    videoRef.current.pause();
                  }
                }}
                style={{ flex: 1, accentColor: "var(--primary)" }}
              />
              <span style={{ fontSize: 10, fontFamily: "var(--font-mono)", color: "var(--text-muted)", minWidth: 40 }}>
                {videoTime.toFixed(1)}s
              </span>
            </div>

            {/* Analysis panel */}
            <div style={{ flex: 1, overflow: "auto", padding: "16px 24px" }}>
              {/* Pipeline stage gallery — placed FIRST so it's directly below the
                  video. Mirrors the legacy /stages gallery UX but scoped to this clip. */}
              {stageFrames.length > 0 && (() => {
                const cur = currentStageFrame();
                const tabs: { id: typeof stageTab; label: string; key: keyof AclStageFrame["urls"] }[] = [
                  { id: "all",          label: "All stages",     key: "input" },
                  { id: "input",        label: "Input",          key: "input" },
                  { id: "yolo",         label: "YOLO bboxes",    key: "yolo" },
                  { id: "mask_overlay", label: "SAM 2 masks",    key: "mask_overlay" },
                  { id: "mesh",         label: "SAM 3D mesh",    key: "mesh" },
                  { id: "side_by_side", label: "Side-by-side",   key: "side_by_side" },
                ];
                const panelDefs: { title: string; key: keyof AclStageFrame["urls"] }[] = [
                  { title: "1. Input",            key: "input" },
                  { title: "2. YOLO11x bboxes",   key: "yolo" },
                  { title: "3. SAM 2 masks",      key: "mask_overlay" },
                  { title: "4. SAM 3D mesh",      key: "mesh" },
                  { title: "5. Side-by-side",    key: "side_by_side" },
                ];
                return (
                  <div style={{ marginBottom: 18, paddingBottom: 14, borderBottom: "1px solid var(--divider)" }}>
                    <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 10, flexWrap: "wrap" }}>
                      <p style={{ fontSize: 10, fontWeight: 700, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.04em", margin: 0 }}>
                        Pipeline stages ({stageFrames.length} frames)
                      </p>
                      <span style={{ fontSize: 10, color: "var(--text-muted)", fontFamily: "var(--font-mono)" }}>
                        current = F{cur?.seq ?? "—"} · scrub video or click a frame chip · stage tab also changes the video view
                      </span>
                    </div>

                    {/* Stage filter tabs */}
                    <div style={{ display: "flex", gap: 4, flexWrap: "wrap", marginBottom: 8 }}>
                      {tabs.map((t) => (
                        <button
                          key={t.id}
                          onClick={() => setStageTab(t.id)}
                          style={{
                            fontSize: 10, fontFamily: "inherit", padding: "4px 10px",
                            borderRadius: 4, border: "none", cursor: "pointer",
                            fontWeight: stageTab === t.id ? 700 : 400,
                            background: stageTab === t.id ? "var(--text)" : "var(--surface)",
                            color: stageTab === t.id ? "var(--surface)" : "var(--text)",
                          }}
                        >
                          {t.label}
                        </button>
                      ))}
                    </div>

                    {/* Processed frames chip row */}
                    <div style={{ display: "flex", gap: 3, flexWrap: "wrap", marginBottom: 12 }}>
                      {stageFrames.map((f) => {
                        const active = cur?.seq === f.seq;
                        return (
                          <button
                            key={f.seq}
                            onClick={() => {
                              if (videoRef.current) {
                                videoRef.current.currentTime = f.seq / (trackingFps || 30);
                                videoRef.current.pause();
                              }
                            }}
                            style={{
                              fontSize: 9, fontFamily: "var(--font-mono)", padding: "2px 6px",
                              borderRadius: 3, border: "none", cursor: "pointer",
                              fontWeight: active ? 700 : 400,
                              background: active ? "var(--primary)" : "var(--hover)",
                              color: active ? "#fff" : "var(--text-muted)",
                            }}
                          >F{f.seq}</button>
                        );
                      })}
                    </div>

                    {/* Stage panels */}
                    {cur ? (
                      stageTab === "all" ? (
                        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
                          {panelDefs.map((p) => {
                            const raw = cur.urls[p.key];
                            const src = typeof raw === "string" ? aclFrameArtifactUrl(raw) : null;
                            return (
                              <div key={p.key} style={{ background: "var(--surface)", borderRadius: 6, padding: 8 }}>
                                <p style={{ fontSize: 10, fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.04em", marginBottom: 6 }}>
                                  {p.title}
                                </p>
                                {src ? (
                                  // eslint-disable-next-line @next/next/no-img-element
                                  <img src={src} alt={p.title} style={{ width: "100%", borderRadius: 4, display: "block" }} />
                                ) : (
                                  <p style={{ fontSize: 10, color: "var(--text-muted)" }}>No {p.title.toLowerCase()} for this frame.</p>
                                )}
                              </div>
                            );
                          })}
                        </div>
                      ) : (() => {
                        const active = tabs.find((t) => t.id === stageTab);
                        const raw = active ? cur.urls[active.key] : null;
                        const src = typeof raw === "string" ? aclFrameArtifactUrl(raw) : null;
                        return (
                          <div style={{ background: "var(--surface)", borderRadius: 6, padding: 10 }}>
                            {src ? (
                              // eslint-disable-next-line @next/next/no-img-element
                              <img src={src} alt={active?.label ?? ""} style={{ width: "100%", borderRadius: 4, display: "block" }} />
                            ) : (
                              <p style={{ fontSize: 11, color: "var(--text-muted)" }}>
                                No {active?.label.toLowerCase()} available for frame {cur.seq}.
                              </p>
                            )}
                          </div>
                        );
                      })()
                    ) : (
                      <p style={{ fontSize: 11, color: "var(--text-muted)" }}>Scrub the video to load a frame.</p>
                    )}
                  </div>
                );
              })()}

              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: 14 }}>
                <div>
                  <h1 style={{ fontSize: 16, fontWeight: 700, color: "var(--text)", marginBottom: 2 }}>
                    {selected.clip_name.replace(/_/g, " ")}
                  </h1>
                  <p style={{ fontSize: 11, color: "var(--text-muted)" }}>
                    {selected.scenario_tag?.replace(/_/g, " ")} · frames {selected.window_frames} · {selected.view_type}
                  </p>
                </div>
              </div>

              {/* Key stats from SAM3D */}
              <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 10, marginBottom: 14 }}>
                {[
                  {
                    label: "Peak Valgus",
                    value: selected.peak_knee_valgus !== null ? `${selected.peak_knee_valgus.toFixed(1)}°` : "—",
                    color: selected.peak_knee_valgus !== null && selected.peak_knee_valgus > 12 ? "var(--danger)" : undefined,
                  },
                  {
                    label: "Min Flexion",
                    value: selected.min_knee_flexion !== null ? `${selected.min_knee_flexion.toFixed(1)}°` : "—",
                    color: selected.min_knee_flexion !== null && selected.min_knee_flexion < 30 ? "var(--danger)" : undefined,
                  },
                  {
                    label: "Risk Events",
                    value: `${selected.risk_event_count}`,
                    color: selected.risk_event_count > 5 ? "var(--danger)" : undefined,
                  },
                ].map((s) => (
                  <div key={s.label} style={{
                    background: "var(--surface)", borderRadius: 6, padding: "12px 14px",
                    boxShadow: "0 1px 4px rgba(0,0,0,0.03)",
                  }}>
                    <p style={{ fontSize: 10, color: "var(--text-muted)", marginBottom: 4 }}>{s.label}</p>
                    <p style={{ fontSize: 20, fontWeight: 700, fontFamily: "var(--font-mono)", color: s.color ?? "var(--text)", lineHeight: 1 }}>
                      {s.value}
                    </p>
                  </div>
                ))}
              </div>

              <div style={{ display: "grid", gridTemplateColumns: "1fr 260px", gap: 16 }}>
                {/* Per-person sparklines: side-by-side columns */}
                <div>
                  {personsBio.length > 0 ? (
                    <div style={{ display: "grid", gridTemplateColumns: personsBio.length > 1 ? "1fr 1fr" : "1fr", gap: 16 }}>
                      {personsBio.map((pb) => (
                        <div key={pb.person_id}>
                          <p style={{
                            fontSize: 10, fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.04em",
                            color: PERSON_COLORS[pb.person_id % PERSON_COLORS.length], marginBottom: 6,
                          }}>
                            P{pb.person_id}
                          </p>
                          <Sparkline
                            data={pb.frames.map((b) => b.knee_valgus_l ?? 0)}
                            threshold={12}
                            label="L Knee Valgus"
                            thresholdLabel="12°"
                          />
                          <Sparkline
                            data={pb.frames.map((b) => b.knee_valgus_r ?? 0)}
                            threshold={12}
                            label="R Knee Valgus"
                            thresholdLabel="12°"
                          />
                          <Sparkline
                            data={pb.frames.map((b) => b.knee_flexion_l ?? 0)}
                            threshold={30}
                            label="L Knee Flexion"
                            thresholdLabel="30°"
                            dangerBelow
                          />
                          <Sparkline
                            data={pb.frames.map((b) => b.knee_flexion_r ?? 0)}
                            threshold={30}
                            label="R Knee Flexion"
                            thresholdLabel="30°"
                            dangerBelow
                          />
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div style={{
                      background: "var(--surface)", borderRadius: 6, padding: "20px 16px",
                      textAlign: "center", color: "var(--text-muted)", fontSize: 12,
                    }}>
                      {selected.fit_quality === "poor"
                        ? "Clip was marked poor — no biomechanics data."
                        : "No biomechanics data. Run the pipeline first."}
                    </div>
                  )}

                  {selected.takeaway && (
                    <div style={{
                      marginTop: 12, padding: "12px 14px", borderRadius: 6,
                      background: "var(--surface)", borderLeft: `3px solid ${FIT_COLORS[selected.fit_quality] ?? "var(--divider)"}`,
                    }}>
                      <p style={{ fontSize: 10, fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.04em", marginBottom: 4 }}>
                        Takeaway
                      </p>
                      <p style={{ fontSize: 12, color: "var(--text)", lineHeight: 1.6 }}>{selected.takeaway}</p>
                    </div>
                  )}
                </div>

                {/* Risk events */}
                <div>
                  <p style={{
                    fontSize: 10, fontWeight: 600, color: "var(--text-muted)",
                    textTransform: "uppercase", letterSpacing: "0.04em", marginBottom: 8,
                  }}>
                    Risk Events ({risks.length})
                  </p>
                  {risks.length === 0 ? (
                    <p style={{ fontSize: 11, color: "var(--text-muted)" }}>No risk events detected.</p>
                  ) : (
                    <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                      {risks.map((ev, i) => (
                        <div
                          key={i}
                          style={{
                            background: "var(--surface)", borderRadius: 6, padding: "10px 12px",
                            border: "1px solid transparent",
                            borderLeft: `3px solid ${PERSON_COLORS[ev.person_id % PERSON_COLORS.length]}`,
                            boxShadow: "0 1px 4px rgba(0,0,0,0.03)",
                          }}
                        >
                          <div style={{ display: "flex", gap: 6, alignItems: "center", marginBottom: 2 }}>
                            <span style={{
                              fontSize: 9, fontWeight: 700, padding: "1px 5px", borderRadius: 3,
                              background: `${PERSON_COLORS[ev.person_id % PERSON_COLORS.length]}18`,
                              color: PERSON_COLORS[ev.person_id % PERSON_COLORS.length],
                              fontFamily: "var(--font-mono)",
                            }}>P{ev.person_id}</span>
                            <span style={{ fontSize: 10, fontFamily: "var(--font-mono)", fontWeight: 600, color: "var(--text-muted)" }}>
                              F{ev.frame_seq}
                            </span>
                            <span style={{
                              fontSize: 9, fontWeight: 600, textTransform: "uppercase", padding: "1px 5px", borderRadius: 3,
                              background: ev.severity === "high" ? "var(--danger-light)" : "var(--hover)",
                              color: ev.severity === "high" ? "var(--danger)" : "var(--text-muted)",
                            }}>{ev.severity}</span>
                          </div>
                          <p style={{ fontSize: 12, fontWeight: 500, color: "var(--text)", margin: 0 }}>
                            {ev.event_type.replace(/_/g, " ")}
                          </p>
                          <p style={{ fontSize: 11, color: "var(--text-muted)", marginTop: 1 }}>{ev.description}</p>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>

              {/* Pipeline stage gallery — per-frame artifacts from merged pipeline.
                  Mirrors the legacy /stages page UX but scoped to the selected clip.
                  Only shown when the merged pipeline wrote artifacts for this run. */}
              {stageFrames.length > 0 && (() => {
                const cur = currentStageFrame();
                const tabs: { id: typeof stageTab; label: string; key: keyof AclStageFrame["urls"] }[] = [
                  { id: "all",          label: "All stages",     key: "input" },
                  { id: "input",        label: "Input",          key: "input" },
                  { id: "yolo",         label: "YOLO bboxes",    key: "yolo" },
                  { id: "mask_overlay", label: "SAM 2 masks",    key: "mask_overlay" },
                  { id: "mesh",         label: "SAM 3D mesh",    key: "mesh" },
                  { id: "side_by_side", label: "Side-by-side",   key: "side_by_side" },
                ];
                const panelDefs: { title: string; key: keyof AclStageFrame["urls"] }[] = [
                  { title: "1. Input",            key: "input" },
                  { title: "2. YOLO11x bboxes",   key: "yolo" },
                  { title: "3. SAM 2 masks",      key: "mask_overlay" },
                  { title: "4. SAM 3D mesh",      key: "mesh" },
                  { title: "5. Side-by-side",    key: "side_by_side" },
                ];
                return (
                  <div style={{ marginTop: 18, borderTop: "1px solid var(--divider)", paddingTop: 14 }}>
                    <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 10 }}>
                      <p style={{ fontSize: 10, fontWeight: 700, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.04em", margin: 0 }}>
                        Pipeline ({stageFrames.length} frames)
                      </p>
                      <span style={{ fontSize: 10, color: "var(--text-muted)", fontFamily: "var(--font-mono)" }}>
                        current = F{cur?.seq ?? "—"} · scrub video or click a frame below
                      </span>
                    </div>

                    {/* Stage filter tabs */}
                    <div style={{ display: "flex", gap: 4, flexWrap: "wrap", marginBottom: 10 }}>
                      {tabs.map((t) => (
                        <button
                          key={t.id}
                          onClick={() => setStageTab(t.id)}
                          style={{
                            fontSize: 10, fontFamily: "inherit", padding: "4px 10px",
                            borderRadius: 4, border: "none", cursor: "pointer",
                            fontWeight: stageTab === t.id ? 700 : 400,
                            background: stageTab === t.id ? "var(--text)" : "var(--surface)",
                            color: stageTab === t.id ? "var(--surface)" : "var(--text)",
                          }}
                        >
                          {t.label}
                        </button>
                      ))}
                    </div>

                    {/* Processed frames chip row */}
                    <div style={{ display: "flex", gap: 3, flexWrap: "wrap", marginBottom: 12 }}>
                      {stageFrames.map((f) => {
                        const active = cur?.seq === f.seq;
                        return (
                          <button
                            key={f.seq}
                            onClick={() => {
                              if (videoRef.current) {
                                videoRef.current.currentTime = f.seq / (trackingFps || 30);
                                videoRef.current.pause();
                              }
                            }}
                            style={{
                              fontSize: 9, fontFamily: "var(--font-mono)", padding: "2px 6px",
                              borderRadius: 3, border: "none", cursor: "pointer",
                              fontWeight: active ? 700 : 400,
                              background: active ? "var(--primary)" : "var(--hover)",
                              color: active ? "#fff" : "var(--text-muted)",
                            }}
                          >F{f.seq}</button>
                        );
                      })}
                    </div>

                    {/* Stage panels */}
                    {cur ? (
                      stageTab === "all" ? (
                        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
                          {panelDefs.map((p) => {
                            const raw = cur.urls[p.key];
                            const src = typeof raw === "string" ? aclFrameArtifactUrl(raw) : null;
                            return (
                              <div key={p.key} style={{ background: "var(--surface)", borderRadius: 6, padding: 10 }}>
                                <p style={{ fontSize: 10, fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.04em", marginBottom: 6 }}>
                                  {p.title}
                                </p>
                                {src ? (
                                  // eslint-disable-next-line @next/next/no-img-element
                                  <img src={src} alt={p.title} style={{ width: "100%", borderRadius: 4, display: "block" }} />
                                ) : (
                                  <p style={{ fontSize: 10, color: "var(--text-muted)" }}>No {p.title.toLowerCase()} for this frame.</p>
                                )}
                              </div>
                            );
                          })}
                        </div>
                      ) : (() => {
                        const active = tabs.find((t) => t.id === stageTab);
                        const raw = active ? cur.urls[active.key] : null;
                        const src = typeof raw === "string" ? aclFrameArtifactUrl(raw) : null;
                        return (
                          <div style={{ background: "var(--surface)", borderRadius: 6, padding: 12 }}>
                            {src ? (
                              // eslint-disable-next-line @next/next/no-img-element
                              <img src={src} alt={active?.label ?? ""} style={{ width: "100%", borderRadius: 4, display: "block" }} />
                            ) : (
                              <p style={{ fontSize: 11, color: "var(--text-muted)" }}>
                                No {active?.label.toLowerCase()} available for frame {cur.seq}.
                              </p>
                            )}
                          </div>
                        );
                      })()
                    ) : (
                      <p style={{ fontSize: 11, color: "var(--text-muted)" }}>Scrub the video to load a frame.</p>
                    )}
                  </div>
                );
              })()}

              {/* Candidate frame images */}
              {(selected.has_candidate_image || selected.has_strip_image) && (
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16, marginTop: 16 }}>
                  {selected.has_candidate_image && (
                    <div>
                      <p style={{ fontSize: 10, fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.04em", marginBottom: 8 }}>
                        Candidate Frame
                      </p>
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img
                        src={aclPilotImageUrl(selected.clip_name, "candidate_frame.jpg")}
                        alt="Candidate frame"
                        style={{ width: "100%", borderRadius: 6, border: "1px solid var(--divider)" }}
                      />
                    </div>
                  )}
                  {selected.has_strip_image && (
                    <div>
                      <p style={{ fontSize: 10, fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.04em", marginBottom: 8 }}>
                        Contact Window Strip
                      </p>
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img
                        src={aclPilotImageUrl(selected.clip_name, "contact_window_strip.jpg")}
                        alt="Contact strip"
                        style={{ width: "100%", borderRadius: 6, border: "1px solid var(--divider)" }}
                      />
                    </div>
                  )}
                </div>
              )}
            </div>
          </>
        ) : (
          <div style={{ flex: 1, display: "flex", alignItems: "center", justifyContent: "center" }}>
            <p style={{ fontSize: 13, color: "var(--text-muted)" }}>
              Select a clip from the sidebar to view results.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}

