"use client";

import { useState } from "react";

const trackedPersons = [
  { id: 1, label: "Player #7", team: "Home", color: "#3b82f6", frames: 45, conf: 0.94 },
  { id: 2, label: "Player #10", team: "Home", color: "#8b5cf6", frames: 45, conf: 0.91 },
  { id: 3, label: "Player #4", team: "Away", color: "#d97706", frames: 38, conf: 0.87 },
  { id: 4, label: "Player #9", team: "Away", color: "#dc2626", frames: 42, conf: 0.89 },
  { id: 5, label: "Player #3", team: "Home", color: "#059669", frames: 30, conf: 0.78 },
  { id: 6, label: "Referee", team: "—", color: "#8a8a6e", frames: 45, conf: 0.96 },
];

export default function AnalysisPage() {
  const [frame, setFrame] = useState(12);
  const [selected, setSelected] = useState<number | null>(1);
  const [showBoxes, setShowBoxes] = useState(true);
  const [showSkeleton, setShowSkeleton] = useState(true);
  const [showMesh, setShowMesh] = useState(false);
  const total = 45;

  return (
    <div style={{ padding: 24, maxWidth: 1200, margin: "0 auto" }}>
      <div style={{ marginBottom: 20 }}>
        <h1 style={{ fontSize: 18, fontWeight: 700, color: "var(--text)", letterSpacing: "-0.02em" }}>
          Analysis
        </h1>
        <p style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 2 }}>
          Multi-person tracking & 3D pose visualization
        </p>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 220px", gap: 16 }}>
        {/* Video viewer */}
        <div>
          <div style={{ background: "var(--surface)", borderRadius: 6, boxShadow: "0 1px 3px rgba(0,0,0,0.04)", overflow: "hidden" }}>
            {/* Video frame area */}
            <div style={{ position: "relative", background: "#0e0e0a", aspectRatio: "16/9" }}>
              <div style={{ position: "absolute", inset: 0, display: "flex", alignItems: "center", justifyContent: "center" }}>
                <div style={{ textAlign: "center" }}>
                  <p style={{ fontSize: 12, fontFamily: "var(--font-geist-mono)", color: "#4a4a36" }}>
                    Frame {frame}/{total}
                  </p>
                  <p style={{ fontSize: 10, color: "#3a3a2a", marginTop: 4 }}>
                    chelsea_v_arsenal_clip_04.mp4
                  </p>
                </div>
              </div>

              {/* Mock bounding boxes */}
              {showBoxes && trackedPersons.slice(0, 4).map((p, i) => {
                const positions = [
                  { top: "20%", left: "12%", w: 52, h: 110 },
                  { top: "25%", left: "32%", w: 48, h: 105 },
                  { top: "22%", left: "52%", w: 50, h: 108 },
                  { top: "28%", left: "70%", w: 46, h: 100 },
                ];
                const pos = positions[i];
                return (
                  <div
                    key={p.id}
                    style={{
                      position: "absolute",
                      top: pos.top,
                      left: pos.left,
                      width: pos.w,
                      height: pos.h,
                      border: `1.5px solid ${p.color}`,
                      opacity: selected === p.id ? 1 : 0.6,
                    }}
                  >
                    <span style={{
                      position: "absolute",
                      top: -14,
                      left: 0,
                      fontSize: 8,
                      fontFamily: "var(--font-geist-mono)",
                      fontWeight: 700,
                      padding: "1px 4px",
                      borderRadius: 2,
                      background: p.color,
                      color: "#fff",
                      whiteSpace: "nowrap",
                    }}>
                      {p.label.replace("Player ", "#")} {p.conf}
                    </span>
                  </div>
                );
              })}
            </div>

            {/* Scrubber */}
            <div style={{ display: "flex", alignItems: "center", gap: 8, padding: "8px 14px" }}>
              <button onClick={() => setFrame(Math.max(0, frame - 1))} style={{ background: "none", border: "none", cursor: "pointer", fontSize: 14, color: "var(--text-muted)", padding: "2px 4px" }}>
                ‹
              </button>
              <input
                type="range"
                min={0}
                max={total}
                value={frame}
                onChange={(e) => setFrame(parseInt(e.target.value))}
                style={{ flex: 1, accentColor: "var(--text)" }}
              />
              <button onClick={() => setFrame(Math.min(total, frame + 1))} style={{ background: "none", border: "none", cursor: "pointer", fontSize: 14, color: "var(--text-muted)", padding: "2px 4px" }}>
                ›
              </button>
              <span style={{ fontSize: 10, fontFamily: "var(--font-geist-mono)", color: "var(--text-muted)", width: 50, textAlign: "right" }}>
                {frame}/{total}
              </span>
            </div>
          </div>

          {/* Overlay toggles */}
          <div style={{ display: "flex", alignItems: "center", gap: 6, marginTop: 10 }}>
            <span style={{ fontSize: 9, fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.08em", color: "var(--text-muted)", marginRight: 4 }}>
              Overlays
            </span>
            {[
              { label: "Boxes", active: showBoxes, toggle: () => setShowBoxes(!showBoxes) },
              { label: "Skeleton", active: showSkeleton, toggle: () => setShowSkeleton(!showSkeleton) },
              { label: "3D Mesh", active: showMesh, toggle: () => setShowMesh(!showMesh) },
            ].map((o) => (
              <button
                key={o.label}
                onClick={o.toggle}
                style={{
                  padding: "3px 10px",
                  borderRadius: 4,
                  fontSize: 10,
                  fontWeight: 600,
                  border: "none",
                  cursor: "pointer",
                  background: o.active ? "var(--text)" : "var(--hover)",
                  color: o.active ? "var(--surface)" : "var(--text-muted)",
                  transition: "all 0.15s",
                }}
              >
                {o.label}
              </button>
            ))}
          </div>
        </div>

        {/* Person sidebar */}
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div style={{ background: "var(--surface)", borderRadius: 6, boxShadow: "0 1px 3px rgba(0,0,0,0.04)", overflow: "hidden" }}>
            <div style={{ padding: "10px 12px", display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span style={{ fontSize: 9, fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.08em", color: "var(--text-muted)" }}>
                Tracked Persons
              </span>
              <span style={{ fontSize: 10, fontFamily: "var(--font-geist-mono)", color: "var(--text-muted)" }}>
                {trackedPersons.length}
              </span>
            </div>
            {trackedPersons.map((p) => (
              <button
                key={p.id}
                onClick={() => setSelected(selected === p.id ? null : p.id)}
                style={{
                  width: "100%",
                  textAlign: "left",
                  display: "flex",
                  alignItems: "center",
                  gap: 8,
                  padding: "8px 12px",
                  border: "none",
                  borderTop: "1px solid var(--border-light)",
                  background: selected === p.id ? "var(--hover)" : "transparent",
                  cursor: "pointer",
                  transition: "background 0.15s",
                }}
              >
                <span style={{ width: 8, height: 8, borderRadius: "50%", background: p.color, flexShrink: 0 }} />
                <div style={{ flex: 1, minWidth: 0 }}>
                  <p style={{ fontSize: 11, fontWeight: 500, color: "var(--text)" }}>{p.label}</p>
                  <p style={{ fontSize: 9, color: "var(--text-muted)" }}>
                    {p.team} · {p.frames}f · {(p.conf * 100).toFixed(0)}%
                  </p>
                </div>
              </button>
            ))}
          </div>

          {/* Selected person detail */}
          {selected && (() => {
            const p = trackedPersons.find((p) => p.id === selected);
            if (!p) return null;
            return (
              <div style={{ background: "var(--surface)", borderRadius: 6, padding: 12, boxShadow: "0 1px 3px rgba(0,0,0,0.04)" }}>
                <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 8 }}>
                  <span style={{ width: 10, height: 10, borderRadius: "50%", background: p.color }} />
                  <span style={{ fontSize: 12, fontWeight: 600, color: "var(--text)" }}>{p.label}</span>
                </div>
                {[
                  { k: "Team", v: p.team },
                  { k: "Frames", v: String(p.frames) },
                  { k: "Confidence", v: p.conf.toFixed(2) },
                  { k: "3D Mesh", v: "ready" },
                ].map((row) => (
                  <div key={row.k} style={{ display: "flex", justifyContent: "space-between", padding: "3px 0", fontSize: 10 }}>
                    <span style={{ color: "var(--text-muted)" }}>{row.k}</span>
                    <span style={{ fontFamily: "var(--font-geist-mono)", color: "var(--text)" }}>{row.v}</span>
                  </div>
                ))}
              </div>
            );
          })()}
        </div>
      </div>
    </div>
  );
}
