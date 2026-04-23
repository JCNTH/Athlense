"use client";

const comparisons = [
  {
    model: "SAM 3D Body",
    variant: "DINOv3-H+",
    mpjpe: 54.8,
    pck: 86.5,
    latency: "42ms",
    vram: "22GB",
    multiPerson: true,
    temporal: false,
    note: "Best single-frame accuracy",
  },
  {
    model: "SAM-Body4D",
    variant: "v1.0",
    mpjpe: 52.1,
    pck: 87.2,
    latency: "Offline",
    vram: "28GB",
    multiPerson: true,
    temporal: true,
    note: "Temporal consistency, handles occlusion",
  },
  {
    model: "Multi-HMR",
    variant: "SMPL-X",
    mpjpe: 58.3,
    pck: 84.1,
    latency: "95ms",
    vram: "14GB",
    multiPerson: true,
    temporal: false,
    note: "Whole-body (hands + face), single shot",
  },
];

const trackerComparisons = [
  { name: "BoT-SORT", mota: 80.5, hota: 65.0, idf1: 80.2, fps: 30, switches: 210 },
  { name: "ByteTrack", mota: 80.3, hota: 63.1, idf1: 77.3, fps: 60, switches: 320 },
  { name: "OC-SORT", mota: 78.0, hota: 63.2, idf1: 77.5, fps: 45, switches: 250 },
];

export default function ComparePage() {
  return (
    <div style={{ padding: 24, maxWidth: 1100, margin: "0 auto" }}>
      <div style={{ marginBottom: 20 }}>
        <h1 style={{ fontSize: 18, fontWeight: 700, color: "var(--text)", letterSpacing: "-0.02em" }}>
          Compare
        </h1>
        <p style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 2 }}>
          Side-by-side model and tracker comparison
        </p>
      </div>

      {/* 3D Model comparison */}
      <div style={{ background: "var(--surface)", borderRadius: 6, boxShadow: "0 1px 3px rgba(0,0,0,0.04)", overflow: "hidden", marginBottom: 16 }}>
        <div style={{ padding: "10px 14px" }}>
          <span style={{ fontSize: 9, fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.08em", color: "var(--text-muted)" }}>
            3D Mesh Recovery Models
          </span>
        </div>
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "140px 90px 70px 60px 70px 70px 60px 60px 1fr",
            padding: "6px 14px",
            fontSize: 9,
            fontWeight: 700,
            textTransform: "uppercase",
            letterSpacing: "0.06em",
            color: "var(--text-muted)",
            borderTop: "1px solid var(--border-light)",
          }}
        >
          <span>Model</span>
          <span>Variant</span>
          <span style={{ textAlign: "right" }}>MPJPE↓</span>
          <span style={{ textAlign: "right" }}>PCK↑</span>
          <span style={{ textAlign: "right" }}>Latency</span>
          <span style={{ textAlign: "right" }}>VRAM</span>
          <span style={{ textAlign: "center" }}>Multi</span>
          <span style={{ textAlign: "center" }}>Temporal</span>
          <span>Note</span>
        </div>
        {comparisons.map((c) => (
          <div
            key={c.model}
            style={{
              display: "grid",
              gridTemplateColumns: "140px 90px 70px 60px 70px 70px 60px 60px 1fr",
              padding: "8px 14px",
              alignItems: "center",
              borderTop: "1px solid var(--border-light)",
              transition: "background 0.15s",
              cursor: "pointer",
            }}
            onMouseEnter={(e) => (e.currentTarget.style.background = "var(--hover)")}
            onMouseLeave={(e) => (e.currentTarget.style.background = "transparent")}
          >
            <span style={{ fontSize: 11, fontWeight: 600, color: "var(--text)" }}>{c.model}</span>
            <span style={{ fontSize: 10, fontFamily: "var(--font-geist-mono)", color: "var(--text-muted)" }}>{c.variant}</span>
            <span style={{ fontSize: 11, fontFamily: "var(--font-geist-mono)", textAlign: "right", color: "var(--text)" }}>{c.mpjpe}</span>
            <span style={{ fontSize: 11, fontFamily: "var(--font-geist-mono)", textAlign: "right", color: "var(--text)" }}>{c.pck}</span>
            <span style={{ fontSize: 10, fontFamily: "var(--font-geist-mono)", textAlign: "right", color: "var(--text-muted)" }}>{c.latency}</span>
            <span style={{ fontSize: 10, fontFamily: "var(--font-geist-mono)", textAlign: "right", color: "var(--text-muted)" }}>{c.vram}</span>
            <span style={{ textAlign: "center", fontSize: 10 }}>{c.multiPerson ? "✓" : "—"}</span>
            <span style={{ textAlign: "center", fontSize: 10 }}>{c.temporal ? "✓" : "—"}</span>
            <span style={{ fontSize: 10, color: "var(--text-muted)" }}>{c.note}</span>
          </div>
        ))}
      </div>

      {/* Tracker comparison */}
      <div style={{ background: "var(--surface)", borderRadius: 6, boxShadow: "0 1px 3px rgba(0,0,0,0.04)", overflow: "hidden", marginBottom: 16 }}>
        <div style={{ padding: "10px 14px" }}>
          <span style={{ fontSize: 9, fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.08em", color: "var(--text-muted)" }}>
            Multi-Person Trackers
          </span>
        </div>
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "120px repeat(5, 1fr)",
            padding: "6px 14px",
            fontSize: 9,
            fontWeight: 700,
            textTransform: "uppercase",
            letterSpacing: "0.06em",
            color: "var(--text-muted)",
            borderTop: "1px solid var(--border-light)",
          }}
        >
          <span>Tracker</span>
          <span style={{ textAlign: "right" }}>MOTA↑</span>
          <span style={{ textAlign: "right" }}>HOTA↑</span>
          <span style={{ textAlign: "right" }}>IDF1↑</span>
          <span style={{ textAlign: "right" }}>FPS↑</span>
          <span style={{ textAlign: "right" }}>ID Sw↓</span>
        </div>
        {trackerComparisons.map((t) => (
          <div
            key={t.name}
            style={{
              display: "grid",
              gridTemplateColumns: "120px repeat(5, 1fr)",
              padding: "8px 14px",
              alignItems: "center",
              borderTop: "1px solid var(--border-light)",
              transition: "background 0.15s",
              cursor: "pointer",
            }}
            onMouseEnter={(e) => (e.currentTarget.style.background = "var(--hover)")}
            onMouseLeave={(e) => (e.currentTarget.style.background = "transparent")}
          >
            <span style={{ fontSize: 11, fontWeight: 600, color: "var(--text)" }}>{t.name}</span>
            <span style={{ fontSize: 11, fontFamily: "var(--font-geist-mono)", textAlign: "right", color: "var(--text)" }}>{t.mota}</span>
            <span style={{ fontSize: 11, fontFamily: "var(--font-geist-mono)", textAlign: "right", color: "var(--text)" }}>{t.hota}</span>
            <span style={{ fontSize: 11, fontFamily: "var(--font-geist-mono)", textAlign: "right", color: "var(--text)" }}>{t.idf1}</span>
            <span style={{ fontSize: 11, fontFamily: "var(--font-geist-mono)", textAlign: "right", color: "var(--text-muted)" }}>{t.fps}</span>
            <span style={{ fontSize: 11, fontFamily: "var(--font-geist-mono)", textAlign: "right", color: "var(--text-muted)" }}>{t.switches}</span>
          </div>
        ))}
      </div>

      {/* Bar chart comparison */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
        <div style={{ background: "var(--surface)", borderRadius: 6, padding: 14, boxShadow: "0 1px 3px rgba(0,0,0,0.04)" }}>
          <p style={{ fontSize: 9, fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.08em", color: "var(--text-muted)", marginBottom: 10 }}>
            MPJPE (mm) — Lower is better
          </p>
          {comparisons.map((c) => (
            <div key={c.model} style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 6 }}>
              <span style={{ fontSize: 10, color: "var(--text-secondary)", width: 90, flexShrink: 0 }}>{c.model}</span>
              <div style={{ flex: 1, height: 6, background: "var(--hover)", borderRadius: 3, overflow: "hidden" }}>
                <div style={{ width: `${(c.mpjpe / 70) * 100}%`, height: "100%", background: "var(--text)", borderRadius: 3 }} />
              </div>
              <span style={{ fontSize: 10, fontFamily: "var(--font-geist-mono)", color: "var(--text)", width: 36, textAlign: "right" }}>{c.mpjpe}</span>
            </div>
          ))}
        </div>

        <div style={{ background: "var(--surface)", borderRadius: 6, padding: 14, boxShadow: "0 1px 3px rgba(0,0,0,0.04)" }}>
          <p style={{ fontSize: 9, fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.08em", color: "var(--text-muted)", marginBottom: 10 }}>
            MOTA — Higher is better
          </p>
          {trackerComparisons.map((t) => (
            <div key={t.name} style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 6 }}>
              <span style={{ fontSize: 10, color: "var(--text-secondary)", width: 90, flexShrink: 0 }}>{t.name}</span>
              <div style={{ flex: 1, height: 6, background: "var(--hover)", borderRadius: 3, overflow: "hidden" }}>
                <div style={{ width: `${(t.mota / 100) * 100}%`, height: "100%", background: "var(--accent)", borderRadius: 3 }} />
              </div>
              <span style={{ fontSize: 10, fontFamily: "var(--font-geist-mono)", color: "var(--text)", width: 36, textAlign: "right" }}>{t.mota}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
