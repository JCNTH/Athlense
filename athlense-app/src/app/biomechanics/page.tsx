"use client";

import { useState } from "react";

const jointMetrics = [
  { joint: "L Knee Valgus", value: 14.2, unit: "°", threshold: 12, risk: true },
  { joint: "R Knee Valgus", value: 8.7, unit: "°", threshold: 12, risk: false },
  { joint: "L Knee Flexion", value: 22, unit: "°", threshold: 30, risk: true },
  { joint: "R Knee Flexion", value: 38, unit: "°", threshold: 30, risk: false },
  { joint: "Hip Abduction", value: 18.5, unit: "°", threshold: 25, risk: false },
  { joint: "Trunk Lateral Flexion", value: 11.3, unit: "°", threshold: 15, risk: false },
  { joint: "Ankle Dorsiflexion", value: 6.2, unit: "°", threshold: 10, risk: true },
];

const riskEvents = [
  { frame: 28, type: "Valgus Spike", severity: "high", desc: "L knee valgus 14.2° during cutting maneuver" },
  { frame: 29, type: "Low Flexion", severity: "high", desc: "L knee flexion dropped to 22° at ground contact" },
  { frame: 30, type: "Flat Foot", severity: "med", desc: "Flat-footed ground contact detected" },
  { frame: 32, type: "Trunk Shift", severity: "low", desc: "Lateral trunk flexion during deceleration" },
];

const timelineData = Array.from({ length: 45 }, (_, i) => ({
  valgus: 4 + Math.sin(i * 0.3) * 5 + (i > 25 && i < 35 ? 8 : 0),
  flexion: 35 + Math.cos(i * 0.2) * 15 - (i > 28 && i < 33 ? 15 : 0),
}));

function Sparkline({ data, danger, label }: { data: number[]; danger: number; label: string }) {
  const max = Math.max(...data);
  const min = Math.min(...data);
  const range = max - min || 1;
  const w = 220;
  const h = 40;
  const points = data.map((v, i) => `${(i / (data.length - 1)) * w},${h - ((v - min) / range) * h}`).join(" ");
  const dangerY = h - ((danger - min) / range) * h;

  return (
    <div style={{ background: "var(--surface)", borderRadius: 6, padding: 12, boxShadow: "0 1px 3px rgba(0,0,0,0.04)" }}>
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
        <span style={{ fontSize: 9, fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.08em", color: "var(--text-muted)" }}>
          {label}
        </span>
        <span style={{ fontSize: 9, fontFamily: "var(--font-geist-mono)", color: "var(--text-muted)" }}>
          threshold: {danger}°
        </span>
      </div>
      <svg width={w} height={h} style={{ display: "block" }}>
        <rect x={0} y={0} width={w} height={Math.max(0, dangerY)} fill="var(--danger-bg)" />
        <line x1={0} y1={dangerY} x2={w} y2={dangerY} stroke="var(--danger)" strokeWidth={0.5} strokeDasharray="3 3" opacity={0.4} />
        <polyline points={points} fill="none" stroke="var(--text)" strokeWidth={1.5} strokeLinejoin="round" />
      </svg>
    </div>
  );
}

export default function BiomechanicsPage() {
  return (
    <div style={{ padding: 24, maxWidth: 1200, margin: "0 auto" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: 20 }}>
        <div>
          <h1 style={{ fontSize: 18, fontWeight: 700, color: "var(--text)", letterSpacing: "-0.02em" }}>
            Biomechanics
          </h1>
          <p style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 2 }}>
            Joint angles, injury risk, temporal analysis
          </p>
        </div>
        <select style={{ fontSize: 11, fontWeight: 600, padding: "5px 10px", borderRadius: 4, border: "1px solid var(--border)", background: "var(--surface)", color: "var(--text)" }}>
          <option>Player #7 (Home)</option>
          <option>Player #10 (Home)</option>
          <option>Player #4 (Away)</option>
        </select>
      </div>

      {/* Summary cards */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 12, marginBottom: 20 }}>
        <div style={{ background: "var(--surface)", borderRadius: 6, padding: "12px 14px", boxShadow: "0 1px 3px rgba(0,0,0,0.04)" }}>
          <p style={{ fontSize: 9, fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.08em", color: "var(--text-muted)", marginBottom: 4 }}>
            Overall Risk
          </p>
          <p style={{ fontSize: 20, fontWeight: 700, fontFamily: "var(--font-geist-mono)", color: "var(--danger)", lineHeight: 1 }}>
            HIGH
          </p>
          <p style={{ fontSize: 10, color: "var(--text-muted)", marginTop: 4 }}>
            3 risk factors in frames 28-32
          </p>
        </div>
        <div style={{ background: "var(--surface)", borderRadius: 6, padding: "12px 14px", boxShadow: "0 1px 3px rgba(0,0,0,0.04)" }}>
          <p style={{ fontSize: 9, fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.08em", color: "var(--text-muted)", marginBottom: 4 }}>
            Peak Knee Valgus
          </p>
          <p style={{ fontSize: 20, fontWeight: 700, fontFamily: "var(--font-geist-mono)", color: "var(--text)", lineHeight: 1 }}>
            14.2<span style={{ fontSize: 13, color: "var(--text-muted)" }}>°</span>
          </p>
          <p style={{ fontSize: 10, color: "var(--danger)", marginTop: 4 }}>
            Above 12° threshold
          </p>
        </div>
        <div style={{ background: "var(--surface)", borderRadius: 6, padding: "12px 14px", boxShadow: "0 1px 3px rgba(0,0,0,0.04)" }}>
          <p style={{ fontSize: 9, fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.08em", color: "var(--text-muted)", marginBottom: 4 }}>
            Min Knee Flexion
          </p>
          <p style={{ fontSize: 20, fontWeight: 700, fontFamily: "var(--font-geist-mono)", color: "var(--text)", lineHeight: 1 }}>
            22<span style={{ fontSize: 13, color: "var(--text-muted)" }}>°</span>
          </p>
          <p style={{ fontSize: 10, color: "var(--danger)", marginTop: 4 }}>
            Below 30° threshold
          </p>
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 260px", gap: 16 }}>
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          {/* Joint metrics table */}
          <div style={{ background: "var(--surface)", borderRadius: 6, boxShadow: "0 1px 3px rgba(0,0,0,0.04)", overflow: "hidden" }}>
            <div style={{ padding: "10px 14px" }}>
              <span style={{ fontSize: 9, fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.08em", color: "var(--text-muted)" }}>
                Joint Metrics — Frame 28
              </span>
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 70px 70px 30px", padding: "5px 14px", fontSize: 9, fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.08em", color: "var(--text-muted)", borderTop: "1px solid var(--border-light)" }}>
              <span>Metric</span>
              <span style={{ textAlign: "right" }}>Value</span>
              <span style={{ textAlign: "right" }}>Threshold</span>
              <span></span>
            </div>
            {jointMetrics.map((m) => (
              <div
                key={m.joint}
                style={{
                  display: "grid",
                  gridTemplateColumns: "1fr 70px 70px 30px",
                  padding: "7px 14px",
                  alignItems: "center",
                  borderTop: "1px solid var(--border-light)",
                  background: m.risk ? "var(--danger-bg)" : "transparent",
                }}
              >
                <span style={{ fontSize: 11, fontWeight: m.risk ? 600 : 400, color: m.risk ? "var(--text)" : "var(--text-secondary)" }}>
                  {m.joint}
                </span>
                <span style={{ fontSize: 11, fontFamily: "var(--font-geist-mono)", textAlign: "right", fontWeight: m.risk ? 700 : 400, color: m.risk ? "var(--danger)" : "var(--text)" }}>
                  {m.value}{m.unit}
                </span>
                <span style={{ fontSize: 11, fontFamily: "var(--font-geist-mono)", textAlign: "right", color: "var(--text-muted)" }}>
                  {m.threshold}{m.unit}
                </span>
                <span style={{ textAlign: "right", fontSize: 10 }}>
                  {m.risk ? "⚠" : "✓"}
                </span>
              </div>
            ))}
          </div>

          {/* Sparklines */}
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
            <Sparkline data={timelineData.map((d) => d.valgus)} danger={12} label="L Knee Valgus" />
            <Sparkline data={timelineData.map((d) => d.flexion)} danger={30} label="L Knee Flexion" />
          </div>
        </div>

        {/* Risk events */}
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div style={{ background: "var(--surface)", borderRadius: 6, boxShadow: "0 1px 3px rgba(0,0,0,0.04)", overflow: "hidden" }}>
            <div style={{ padding: "10px 12px" }}>
              <span style={{ fontSize: 9, fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.08em", color: "var(--text-muted)" }}>
                Risk Events
              </span>
            </div>
            {riskEvents.map((ev, i) => (
              <div key={i} style={{ padding: "8px 12px", borderTop: "1px solid var(--border-light)" }}>
                <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 3 }}>
                  <span style={{ fontSize: 9, fontFamily: "var(--font-geist-mono)", fontWeight: 700, color: "var(--text-muted)" }}>
                    F{ev.frame}
                  </span>
                  <span style={{
                    fontSize: 8,
                    fontWeight: 700,
                    textTransform: "uppercase",
                    padding: "1px 5px",
                    borderRadius: 2,
                    background: ev.severity === "high" ? "var(--danger-bg)" : ev.severity === "med" ? "rgba(180,130,30,0.08)" : "var(--hover)",
                    color: ev.severity === "high" ? "var(--danger)" : ev.severity === "med" ? "#8a6e14" : "var(--text-muted)",
                  }}>
                    {ev.severity}
                  </span>
                </div>
                <p style={{ fontSize: 11, fontWeight: 500, color: "var(--text)" }}>{ev.type}</p>
                <p style={{ fontSize: 10, color: "var(--text-muted)", marginTop: 1 }}>{ev.desc}</p>
              </div>
            ))}
          </div>

          {/* ACL checklist */}
          <div style={{ background: "var(--surface)", borderRadius: 6, padding: 12, boxShadow: "0 1px 3px rgba(0,0,0,0.04)" }}>
            <p style={{ fontSize: 9, fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.08em", color: "var(--text-muted)", marginBottom: 8 }}>
              ACL Risk Factors
            </p>
            {[
              { factor: "Knee valgus > 12°", detected: true },
              { factor: "Knee flexion < 30° at contact", detected: true },
              { factor: "Flat-footed contact", detected: true },
              { factor: "Lateral trunk flexion > 15°", detected: false },
              { factor: "Hip internal rotation", detected: false },
            ].map((f) => (
              <div key={f.factor} style={{ display: "flex", alignItems: "center", gap: 6, padding: "3px 0", fontSize: 10 }}>
                <span style={{ width: 5, height: 5, borderRadius: "50%", background: f.detected ? "var(--danger)" : "var(--success)", flexShrink: 0 }} />
                <span style={{ color: f.detected ? "var(--text)" : "var(--text-muted)", fontWeight: f.detected ? 500 : 400 }}>
                  {f.factor}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
