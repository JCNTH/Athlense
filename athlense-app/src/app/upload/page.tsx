"use client";

import { useState } from "react";

const existingClips = [
  { name: "chelsea_v_arsenal_clip_04.mp4", sport: "Soccer", duration: "0:32", fps: 30 },
  { name: "lakers_v_celtics_q3.mp4", sport: "Basketball", duration: "1:15", fps: 60 },
  { name: "wcup_arg_fra_tackle_seq.mp4", sport: "Soccer", duration: "0:08", fps: 30 },
  { name: "nba_finals_fast_break.mp4", sport: "Basketball", duration: "0:22", fps: 60 },
  { name: "epl_acl_incident_ref_23.mp4", sport: "Soccer", duration: "0:05", fps: 30 },
  { name: "bundesliga_tackle_compilation.mp4", sport: "Soccer", duration: "2:10", fps: 30 },
];

export default function UploadPage() {
  const [dragOver, setDragOver] = useState(false);

  return (
    <div style={{ padding: 24, maxWidth: 900, margin: "0 auto" }}>
      <div style={{ marginBottom: 24 }}>
        <h1 style={{ fontSize: 18, fontWeight: 700, color: "var(--text)", letterSpacing: "-0.02em" }}>
          Upload
        </h1>
        <p style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 2 }}>
          Ingest sports video for SAM3D analysis
        </p>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12, marginBottom: 20 }}>
        {/* File upload */}
        <div style={{ background: "var(--surface)", borderRadius: 6, padding: 14, boxShadow: "0 1px 3px rgba(0,0,0,0.04)" }}>
          <p style={{ fontSize: 9, fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.08em", color: "var(--text-muted)", marginBottom: 10 }}>
            File Upload
          </p>
          <div
            style={{
              display: "flex",
              flexDirection: "column",
              alignItems: "center",
              justifyContent: "center",
              padding: "36px 16px",
              borderRadius: 5,
              border: "1px dashed var(--border)",
              background: dragOver ? "var(--hover)" : "transparent",
              cursor: "pointer",
              transition: "background 0.15s",
            }}
            onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => { e.preventDefault(); setDragOver(false); }}
          >
            <p style={{ fontSize: 11, fontWeight: 500, color: "var(--text-secondary)" }}>
              Drop video file here
            </p>
            <p style={{ fontSize: 10, color: "var(--text-muted)", marginTop: 4 }}>
              MP4, MOV, AVI · Max 500 MB
            </p>
          </div>
          <div style={{ display: "flex", gap: 8, marginTop: 10 }}>
            <select style={{ flex: 1, fontSize: 11, padding: "5px 8px", borderRadius: 4, border: "1px solid var(--border)", background: "var(--surface)", color: "var(--text)" }}>
              <option>Soccer</option>
              <option>Basketball</option>
              <option>Running</option>
              <option>Other</option>
            </select>
            <button style={{ padding: "5px 14px", borderRadius: 4, background: "var(--text)", color: "var(--surface)", fontSize: 11, fontWeight: 600, border: "none", cursor: "pointer" }}>
              Upload
            </button>
          </div>
        </div>

        {/* URL ingest */}
        <div style={{ background: "var(--surface)", borderRadius: 6, padding: 14, boxShadow: "0 1px 3px rgba(0,0,0,0.04)" }}>
          <p style={{ fontSize: 9, fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.08em", color: "var(--text-muted)", marginBottom: 10 }}>
            URL / YouTube Ingest
          </p>
          <input
            type="text"
            placeholder="Paste YouTube or video URL..."
            style={{ width: "100%", fontSize: 11, padding: "6px 8px", borderRadius: 4, border: "1px solid var(--border)", background: "var(--surface)", color: "var(--text)", outline: "none", marginBottom: 10 }}
          />
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8, marginBottom: 10 }}>
            <div>
              <label style={{ fontSize: 10, color: "var(--text-muted)", display: "block", marginBottom: 3 }}>Start (sec)</label>
              <input type="number" defaultValue={0} style={{ width: "100%", fontSize: 11, fontFamily: "var(--font-geist-mono)", padding: "5px 8px", borderRadius: 4, border: "1px solid var(--border)", background: "var(--surface)", color: "var(--text)" }} />
            </div>
            <div>
              <label style={{ fontSize: 10, color: "var(--text-muted)", display: "block", marginBottom: 3 }}>End (sec)</label>
              <input type="number" defaultValue={30} style={{ width: "100%", fontSize: 11, fontFamily: "var(--font-geist-mono)", padding: "5px 8px", borderRadius: 4, border: "1px solid var(--border)", background: "var(--surface)", color: "var(--text)" }} />
            </div>
          </div>
          <button style={{ width: "100%", padding: "6px 12px", borderRadius: 4, background: "transparent", border: "1px solid var(--border)", color: "var(--text-secondary)", fontSize: 11, fontWeight: 600, cursor: "pointer" }}>
            Search & Ingest
          </button>
        </div>
      </div>

      {/* Video library */}
      <div style={{ background: "var(--surface)", borderRadius: 6, boxShadow: "0 1px 3px rgba(0,0,0,0.04)", overflow: "hidden" }}>
        <div style={{ padding: "10px 14px", display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <span style={{ fontSize: 9, fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.08em", color: "var(--text-muted)" }}>
            Video Library
          </span>
          <span style={{ fontSize: 10, fontFamily: "var(--font-geist-mono)", color: "var(--text-muted)" }}>
            {existingClips.length} clips
          </span>
        </div>

        {/* Header row */}
        <div style={{ display: "grid", gridTemplateColumns: "1fr 80px 70px 50px 50px", padding: "6px 14px", fontSize: 9, fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.08em", color: "var(--text-muted)", borderTop: "1px solid var(--border-light)" }}>
          <span>Filename</span>
          <span>Sport</span>
          <span>Duration</span>
          <span>FPS</span>
          <span></span>
        </div>

        {existingClips.map((clip) => (
          <div
            key={clip.name}
            style={{ display: "grid", gridTemplateColumns: "1fr 80px 70px 50px 50px", padding: "8px 14px", alignItems: "center", borderTop: "1px solid var(--border-light)", cursor: "pointer", transition: "background 0.15s" }}
            onMouseEnter={(e) => (e.currentTarget.style.background = "var(--hover)")}
            onMouseLeave={(e) => (e.currentTarget.style.background = "transparent")}
          >
            <span style={{ fontSize: 11, fontWeight: 500, color: "var(--text)" }}>{clip.name}</span>
            <span style={{ fontSize: 11, color: "var(--text-muted)" }}>{clip.sport}</span>
            <span style={{ fontSize: 11, fontFamily: "var(--font-geist-mono)", color: "var(--text-muted)" }}>{clip.duration}</span>
            <span style={{ fontSize: 11, fontFamily: "var(--font-geist-mono)", color: "var(--text-muted)" }}>{clip.fps}</span>
            <button style={{ fontSize: 10, fontWeight: 600, color: "var(--text-secondary)", background: "none", border: "none", cursor: "pointer", textAlign: "right" }}>
              Analyze
            </button>
          </div>
        ))}
      </div>
    </div>
  );
}
