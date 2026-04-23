"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { fetchClips, streamUpload, streamSSE, deleteClip, type Clip, type SSEPayload } from "@/lib/api";
import { SSEProgress } from "@/components/SSEProgress";

export default function LibraryPage() {
  const [clips, setClips] = useState<Clip[]>([]);
  const [loading, setLoading] = useState(true);
  const [dragOver, setDragOver] = useState(false);
  const [uploadEvent, setUploadEvent] = useState<SSEPayload | null>(null);
  const [youtubeUrl, setYoutubeUrl] = useState("");
  const [sport, setSport] = useState("soccer");
  const [startS, setStartS] = useState("");
  const [endS, setEndS] = useState("");
  const [ytEvent, setYtEvent] = useState<SSEPayload | null>(null);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const loadClips = useCallback(async () => {
    try {
      const { clips } = await fetchClips();
      setClips(clips);
    } catch {} finally { setLoading(false); }
  }, []);

  useEffect(() => { loadClips(); }, [loadClips]);

  const handleFile = (file: File) => {
    setUploadEvent({ step: "starting", status: "active", detail: "Starting upload..." });
    streamUpload(file, sport, (ev) => {
      setUploadEvent(ev);
      if (ev.status === "done") {
        setTimeout(() => { setUploadEvent(null); loadClips(); }, 1000);
      }
    });
  };

  const handleYouTube = () => {
    if (!youtubeUrl) return;
    setYtEvent({ step: "starting", status: "active", detail: "Starting YouTube ingest..." });
    streamSSE("/upload/youtube", {
      url: youtubeUrl,
      sport,
      start_s: startS ? parseFloat(startS) : null,
      end_s: endS ? parseFloat(endS) : null,
    }, (ev) => {
      setYtEvent(ev);
      if (ev.status === "done") {
        setYoutubeUrl("");
        setTimeout(() => { setYtEvent(null); loadClips(); }, 1000);
      }
    });
  };

  const handleDelete = async (clipId: string) => {
    try {
      setDeleteError(null);
      await deleteClip(clipId);
      loadClips();
    } catch (err) {
      console.error("Failed to delete clip:", err);
      setDeleteError(clipId);
      setTimeout(() => setDeleteError(null), 4000);
    }
  };

  const formatDuration = (s: number | null) => {
    if (s === null) return "—";
    const m = Math.floor(s / 60);
    const sec = Math.floor(s % 60);
    return `${m}:${sec.toString().padStart(2, "0")}`;
  };

  return (
    <div style={{ padding: "28px 32px", maxWidth: 860, margin: "0 auto" }}>
      <h1 style={{ fontSize: 18, fontWeight: 700, color: "var(--text)", marginBottom: 4 }}>Library</h1>
      <p style={{ fontSize: 13, color: "var(--text-muted)", marginBottom: 24 }}>
        Upload and manage video clips for analysis.
      </p>

      {/* Upload zone */}
      <div
        style={{
          display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center",
          padding: "28px 20px", borderRadius: 8, marginBottom: 8, cursor: "pointer",
          border: "1.5px dashed rgba(0,0,0,0.12)",
          background: dragOver ? "rgba(79,93,117,0.04)" : "transparent",
          transition: "all 0.2s",
        }}
        onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => { e.preventDefault(); setDragOver(false); const f = e.dataTransfer.files[0]; if (f) handleFile(f); }}
        onClick={() => fileRef.current?.click()}
      >
        <input ref={fileRef} type="file" accept="video/*" hidden onChange={(e) => { const f = e.target.files?.[0]; if (f) handleFile(f); }} />
        <p style={{ fontSize: 13, fontWeight: 500, color: "var(--text-secondary)" }}>Drop video files here, or click to browse</p>
        <p style={{ fontSize: 11, color: "var(--text-muted)", marginTop: 4 }}>MP4, MOV, AVI up to 500 MB</p>
      </div>
      <SSEProgress event={uploadEvent} />

      {/* YouTube ingest */}
      <div style={{ display: "flex", gap: 6, alignItems: "flex-end", marginBottom: 8 }}>
        <div style={{ flex: 1 }}>
          <input
            value={youtubeUrl}
            onChange={(e) => setYoutubeUrl(e.target.value)}
            placeholder="YouTube URL..."
            style={{ width: "100%", fontSize: 12, padding: "6px 10px", borderRadius: 5, border: "1px solid var(--divider)", background: "var(--surface)", color: "var(--text)", outline: "none" }}
          />
        </div>
        <input value={startS} onChange={(e) => setStartS(e.target.value)} placeholder="start" style={{ width: 50, fontSize: 11, fontFamily: "var(--font-mono)", padding: "6px 6px", borderRadius: 5, border: "1px solid var(--divider)", background: "var(--surface)", color: "var(--text)", textAlign: "center" }} />
        <input value={endS} onChange={(e) => setEndS(e.target.value)} placeholder="end" style={{ width: 50, fontSize: 11, fontFamily: "var(--font-mono)", padding: "6px 6px", borderRadius: 5, border: "1px solid var(--divider)", background: "var(--surface)", color: "var(--text)", textAlign: "center" }} />
        <select value={sport} onChange={(e) => setSport(e.target.value)} style={{ fontSize: 11, padding: "6px 8px", borderRadius: 5, border: "1px solid var(--divider)", background: "var(--surface)", color: "var(--text)", fontFamily: "inherit" }}>
          <option>soccer</option>
          <option>basketball</option>
          <option>running</option>
          <option>other</option>
        </select>
        <button onClick={handleYouTube} style={{ padding: "6px 14px", borderRadius: 5, background: "var(--primary)", color: "#fff", border: "none", fontSize: 11, fontWeight: 600, cursor: "pointer", whiteSpace: "nowrap" }}>
          Ingest
        </button>
      </div>
      <SSEProgress event={ytEvent} />

      {/* Clip list */}
      <div style={{ background: "var(--surface)", borderRadius: 8, overflow: "hidden", boxShadow: "0 1px 4px rgba(0,0,0,0.03)", marginTop: 16 }}>
        {loading ? (
          <p style={{ padding: 20, fontSize: 12, color: "var(--text-muted)", textAlign: "center" }}>Loading clips...</p>
        ) : clips.length === 0 ? (
          <p style={{ padding: 20, fontSize: 12, color: "var(--text-muted)", textAlign: "center" }}>No clips yet. Upload a video to get started.</p>
        ) : (
          clips.map((clip, i) => (
            <div
              key={clip.clip_id}
              style={{
                display: "flex", alignItems: "center", padding: "11px 16px",
                borderTop: i > 0 ? "1px solid var(--divider)" : "none",
                transition: "background 0.15s",
              }}
              onMouseEnter={(e) => (e.currentTarget.style.background = "var(--hover)")}
              onMouseLeave={(e) => (e.currentTarget.style.background = "transparent")}
            >
              <div style={{ display: "flex", alignItems: "center", flex: 1, color: "inherit", gap: 12 }}>
                <div style={{ width: 44, height: 30, borderRadius: 4, background: "#e8e8e0", display: "flex", alignItems: "center", justifyContent: "center", fontSize: 9, color: "var(--text-muted)", flexShrink: 0 }}>
                  ▶
                </div>
                <div style={{ flex: 1, minWidth: 0 }}>
                  <p style={{ fontSize: 13, fontWeight: 500, color: "var(--text)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{clip.filename}</p>
                  <p style={{ fontSize: 11, color: "var(--text-muted)", marginTop: 1 }}>
                    {clip.sport} · {formatDuration(clip.clip_duration_s)} · {clip.recording_fps}fps
                    {clip.source === "youtube" && " · YouTube"}
                  </p>
                </div>
              </div>
              <button
                onClick={(e) => { e.stopPropagation(); if (window.confirm(`Delete "${clip.filename}"? This cannot be undone.`)) handleDelete(clip.clip_id); }}
                style={{ fontSize: 10, color: "var(--text-muted)", background: "none", border: "none", cursor: "pointer", padding: "4px 6px" }}
                title="Delete clip"
              >
                ×
              </button>
              {deleteError === clip.clip_id && (
                <span style={{ fontSize: 10, color: "var(--danger)", marginLeft: 4 }}>
                  Delete failed
                </span>
              )}
            </div>
          ))
        )}
      </div>
    </div>
  );
}
